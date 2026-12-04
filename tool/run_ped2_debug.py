"""Train progressive Ped2 variants on the same fixed clips, with held-out train videos."""
import argparse
import csv
from pathlib import Path
import subprocess
import sys

import torch

from dataset.vad_frames import frame_paths, read_frames
from tool.evaluate_vad import load_model


VARIANTS = {
    "D01": ("none", "replace", "direct"),
    "D02": ("feature", "loss-only", "direct"),
    "D03": ("feature", "replace", "direct"),
    "D04": ("dual", "replace", "direct"),
    "D05": ("dual", "blend", "residual"),
    "D06": ("dual", "blend", "direct"),
    "R00": ("dual", "replace", "direct"),
    "R01": ("dual", "replace", "direct"),
}


def prepare_split(source, fit_dir):
    videos = sorted(path for path in source.iterdir() if path.is_dir())
    if len(videos) < 6:
        raise ValueError("Need at least six normal training videos")
    fit, held_out = videos[:-4], videos[-4:]
    fit_dir.mkdir(parents=True, exist_ok=True)
    for video in fit:
        link = fit_dir / video.name
        if link.is_symlink() and link.resolve() == video.resolve():
            continue
        link.symlink_to(video.resolve(), target_is_directory=True)
    if {path.name for path in fit_dir.iterdir()} != {path.name for path in fit}:
        raise ValueError(f"Unexpected videos in {fit_dir}; choose a fresh debug directory")
    return held_out


def sample_validation(videos):
    samples = []
    for video in videos:
        paths = frame_paths(video)
        if len(paths) < 5:
            raise ValueError(f"{video} needs at least five frames for Pred validation")
        starts = dict.fromkeys(min(len(paths) - 5, anchor) for anchor in (len(paths) // 4, len(paths) // 2))
        for start in starts:
            samples.append(read_frames(paths[start:start + 5]))
    return torch.stack(samples)


@torch.inference_mode()
def validate(path, validation, device):
    model, _ = load_model(path, "pred", device)
    clip = validation.to(device)
    target = clip[:, :, 4:5]
    previous = clip[:, :, 3:4]
    output = torch.cat([model(x, compute_losses=False)[0] for x in clip[:, :, :4].split(1)])
    assert output.shape == target.shape and torch.isfinite(output).all()
    return {
        "validation_mse": (output - target).square().mean().item(),
        "previous_frame_mse": (previous - target).square().mean().item(),
        "prediction_std_between_clips": output.std(dim=0, unbiased=False).mean().item(),
        "residual_std_between_clips": (output - previous).std(dim=0, unbiased=False).mean().item(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", type=Path, default=Path("data/ped2/train"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=["D01", "D02", "D03", "D04", "D05"],
                        help="R00/R01 isolate loss scaling with Adam and the same decoder path.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=13)
    parser.add_argument("--fixed-clips", type=int, default=8)
    parser.add_argument("--depths", type=int, nargs=2, default=(1, 1))
    parser.add_argument("--feature-centers", type=int, default=64)
    parser.add_argument("--spatial-centers", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--amp", action="store_true", help="Enable CUDA mixed precision during training.")
    args = parser.parse_args()
    if args.epochs < 2 and any(name.startswith("R") for name in args.variants):
        parser.error("R00/R01 need two epochs to include detached and joint training")

    torch.set_num_threads(args.threads)
    fit_dir = args.output_dir / "fit"
    held_out = prepare_split(args.train_dir, fit_dir)
    validation = sample_validation(held_out)
    print("Normal validation videos:", ", ".join(video.name for video in held_out), flush=True)

    results = []
    for name in args.variants:
        clustering, query, head = VARIANTS[name]
        paired = name.startswith("R")
        profile = "paper" if name == "R00" else "balanced"
        cluster_weight = "1" if profile == "paper" else "0.05"
        output = args.output_dir / name
        subprocess.run([
            sys.executable, "-u", "-m", "tool.train_vad",
            "--data-dir", str(fit_dir), "--output-dir", str(output), "--mode", "pred",
            "--device", args.device, "--epochs", str(args.epochs),
            "--fixed-clips", str(args.fixed_clips), "--threads", str(args.threads),
            "--depths", *(str(depth) for depth in args.depths),
            "--feature-centers", str(args.feature_centers), "--spatial-centers", str(args.spatial_centers),
            "--clustering", clustering, "--feature-query", query, "--prediction-head", head,
            "--loss-profile", profile, "--optimizer", "adam" if paired else "adamw",
            "--weight-decay", "0.02", "--warmup-epochs", "1" if paired else "0",
            "--lr", "0.0004" if paired else "0.0001", "--grad-clip", "3",
            "--feature-loss-weight", cluster_weight, "--spatial-loss-weight", cluster_weight,
            "--log-steps", *(["--amp"] if args.amp else []),
        ], check=True)
        with (output / "history.csv").open(newline="") as file:
            history = list(csv.DictReader(file))
        result = {
            "variant": name, "clustering": clustering, "feature_query": query,
            "head": head, "loss_profile": profile,
            "updates": sum(int(row["steps"]) for row in history),
            "first_epoch_pixel_loss": history[0]["pixel_loss"],
            "last_epoch_pixel_loss": history[-1]["pixel_loss"],
            **validate(output / "last.pth", validation, args.device),
        }
        results.append(result)
        with (args.output_dir / "summary.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=result)
            writer.writeheader()
            writer.writerows(results)
        print(result, flush=True)


if __name__ == "__main__":
    main()
