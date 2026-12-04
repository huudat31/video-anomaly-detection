"""Evaluate next-frame prediction or clip reconstruction on labeled videos."""

import argparse
from contextlib import nullcontext
import csv
from functools import lru_cache
from itertools import islice
import json
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
import torch

from dataset.vad_frames import frame_paths, read_frames
from model.backbone import Mymodel, build_model


CLIP_LENGTH = 4
PRECISIONS = ("fp32", "amp-fp16", "amp-bf16")


def read_labels(path, frame_count):
    labels = np.atleast_1d(np.load(path, allow_pickle=False).squeeze())
    if labels.shape != (frame_count,) or not np.isin(labels, (0, 1)).all():
        raise ValueError(f"{path} must contain {frame_count} binary frame labels")
    return labels.astype(np.uint8)


def load_model(path, mode, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint.get("config", {})
    saved_mode = config.get("mode")
    if saved_mode is not None and mode is not None and saved_mode != mode:
        raise ValueError(f"Checkpoint mode is {saved_mode}, requested {mode}")
    mode = mode or saved_mode
    if mode not in ("recon", "pred"):
        raise ValueError("Specify --mode recon or --mode pred for this checkpoint")
    config = {"clustering": "dual", "patch_size": (2, 4, 4), **config, "mode": mode}
    model = build_model(config)
    if checkpoint.get("compactness", True):
        model.encoder_compatness()
    weights = checkpoint.get("model", checkpoint)
    # Older checkpoints were saved by DistributedDataParallel.
    model.load_state_dict({name.removeprefix("module."): value for name, value in weights.items()})
    return model.to(device).eval(), mode


def predict_previous_frame(inputs):
    return (inputs[:, :, -1:],)


def scored_windows(frame_count, window_size, stride, max_windows, pilot_windows):
    starts = range(0, frame_count - window_size + 1, stride)
    if pilot_windows is not None and len(starts) > pilot_windows:
        if pilot_windows == 1:
            return (starts[len(starts) // 2],)
        positions = np.linspace(0, len(starts) - 1, num=pilot_windows, dtype=int)
        return tuple(starts[position] for position in positions)
    return starts[:max_windows]


def amp_dtype_for(device, precision):
    if precision == "fp32":
        return None
    if device.type != "cuda":
        raise ValueError(f"{precision} requires CUDA. Use --precision fp32 on CPU")
    if precision == "amp-bf16":
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported():
                raise ValueError(f"{device} does not support bfloat16. Use --precision amp-fp16 or fp32")
        return torch.bfloat16
    return torch.float16


@torch.inference_mode()
def score_video(
    model, paths, *, mode, device, batch_size=1, stride=1, max_windows=None,
    pilot_windows=None, visual=False, amp_dtype=None, include_mse=False,
):
    """Return frame indices, window PSNR, and an optional image pair and MSE values."""
    predict = mode == "pred"
    window_size = CLIP_LENGTH + int(predict)
    starts = scored_windows(len(paths), window_size, stride, max_windows, pilot_windows)
    if not starts:
        raise ValueError(f"Video needs at least {window_size} frames for {mode}")

    @lru_cache(maxsize=window_size)
    def load_frame(index):
        return read_frames((paths[index],))[:, 0]

    errors = []
    example = None
    model_args = {"compute_losses": False} if isinstance(model, Mymodel) else {}
    remaining = iter(starts)
    while batch := tuple(islice(remaining, batch_size)):
        inputs = torch.stack([
            torch.stack([load_frame(index) for index in range(start, start + CLIP_LENGTH)], dim=1)
            for start in batch
        ]).to(device)
        if predict:
            targets = torch.stack([load_frame(start + CLIP_LENGTH) for start in batch]).unsqueeze(2).to(device)
        else:
            targets = inputs
        autocast = torch.autocast(device_type="cuda", dtype=amp_dtype) if amp_dtype else nullcontext()
        with autocast:
            outputs, *_ = model(inputs, **model_args)
        if outputs.shape != targets.shape:
            raise ValueError(f"Model output {tuple(outputs.shape)} differs from target {tuple(targets.shape)}")
        outputs = outputs.float()
        squared_error = (outputs - targets).square()
        mse = squared_error.mean(dim=(1, 2, 3, 4))
        psnr = -10 * mse.clamp_min(1e-12).log10()
        if include_mse:
            frame_mse = mse if predict else squared_error[:, :, 0].mean(dim=(1, 2, 3))
            errors.append(torch.stack((psnr, mse, frame_mse)).cpu().numpy())
        else:
            errors.append(psnr.unsqueeze(0).cpu().numpy())
        if visual and example is None:
            example = targets[0, :, 0].cpu(), outputs[0, :, 0].cpu()

    values = np.concatenate(errors, axis=1).astype(np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Model produced non-finite error metrics")
    offset = CLIP_LENGTH if predict else 0
    indices = np.asarray(starts) + offset
    if include_mse:
        return indices, values[0], example, values[1], values[2]
    return indices, values[0], example


def anomaly_scores(psnr):
    minimum = psnr.min()
    span = psnr.max() - minimum
    return 1.0 - (psnr - minimum) / span if span else np.zeros_like(psnr)


def plot_roc(labels, scores, auc, path):
    fpr, tpr, _ = roc_curve(labels, scores)
    figure, axis = plt.subplots(figsize=(5.5, 5))
    axis.plot(fpr, tpr, label=f"Micro AUC = {auc:.4f}")
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    axis.set(xlabel="False positive rate", ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1.02))
    axis.legend(loc="lower right")
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def plot_scores(indices, scores, labels, video_id, path):
    figure, axis = plt.subplots(figsize=(8, 3.5))
    axis.fill_between(np.arange(len(labels)), labels, step="mid", alpha=0.2, color="red", label="Ground truth")
    axis.plot(indices, scores, label="Anomaly score", linewidth=1.3)
    axis.set(title=video_id, xlabel="Frame index (zero-based)", ylabel="Normalized score", ylim=(0, 1.05))
    axis.legend(loc="upper right")
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def save_example(example, mode, video_id, index, path):
    target, output = example
    error = (target - output).abs().mean(dim=0)
    figure, axes = plt.subplots(1, 3, figsize=(9, 3.5), layout="constrained")
    figure.suptitle(f"{video_id}, frame {index}")
    axes[0].imshow(target.permute(1, 2, 0).numpy())
    axes[0].set_title("Ground truth")
    axes[1].imshow(output.clamp(0, 1).permute(1, 2, 0).numpy())
    axes[1].set_title("Prediction" if mode == "pred" else "Reconstruction")
    heatmap = axes[2].imshow(error.numpy(), cmap="magma", vmin=0, vmax=max(1e-6, float(error.max())))
    axes[2].set_title("Mean absolute error")
    figure.colorbar(heatmap, ax=axes[2], shrink=0.8)
    for axis in axes:
        axis.axis("off")
    figure.savefig(path, dpi=150)
    plt.close(figure)


def evaluate(args):
    torch.set_num_threads(args.threads)
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Use --device cpu")
    precision = getattr(args, "precision", "fp32")
    amp_dtype = amp_dtype_for(device, precision)
    pilot_windows = getattr(args, "pilot_windows_per_video", None)
    baseline = getattr(args, "baseline", None)
    if baseline and args.mode not in (None, "pred"):
        raise ValueError("--baseline previous-frame requires --mode pred")

    video_dirs = sorted(path for path in args.data_dir.iterdir() if path.is_dir() and not path.name.startswith("."))
    if args.video_id:
        selected = set(args.video_id)
        video_dirs = [path for path in video_dirs if path.name in selected]
        if missing := selected.difference(path.name for path in video_dirs):
            raise ValueError(f"Unknown video IDs: {', '.join(sorted(missing))}")
    if not video_dirs:
        raise ValueError(f"No test videos in {args.data_dir}")

    if baseline:
        model, mode = predict_previous_frame, "pred"
    else:
        model, mode = load_model(args.checkpoint, args.mode, device)
    window_size = CLIP_LENGTH + int(mode == "pred")
    videos = []
    for folder in video_dirs:
        paths = frame_paths(folder)
        if len(paths) < window_size:
            raise ValueError(f"{folder}: expected at least {window_size} frames, found {len(paths)}")
        labels = read_labels(args.label_dir / f"{folder.name}.npy", len(paths))
        videos.append((folder.name, paths, labels))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if (args.output_dir / "metrics.json").exists():
        raise ValueError(f"Evaluation already exists in {args.output_dir}; choose a new output directory")
    all_labels, all_scores = [], []
    scene_results = {}
    artifacts = ["frame_scores.csv"]
    plot_count = min(args.plot_videos, len(videos))
    plot_indices = set(np.linspace(0, len(videos) - 1, num=plot_count, dtype=int))
    start_time = perf_counter()
    scoring_seconds = 0.0
    with (args.output_dir / "frame_scores.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["video_id", "frame_idx", "label", "psnr", "anomaly_score", "mse", "frame_mse"])
        for number, (video_id, paths, labels) in enumerate(videos):
            started_scoring = perf_counter()
            indices, psnr, example, mse, frame_mse = score_video(
                model, paths, mode=mode, device=device, batch_size=args.batch_size,
                stride=args.stride, max_windows=args.max_windows_per_video, visual=number < args.visuals,
                pilot_windows=pilot_windows, amp_dtype=amp_dtype, include_mse=True,
            )
            scoring_seconds += perf_counter() - started_scoring
            scores = anomaly_scores(psnr)
            selected_labels = labels[indices]
            writer.writerows(
                (video_id, *row) for row in zip(indices, selected_labels, psnr, scores, mse, frame_mse)
            )
            file.flush()
            all_labels.append(selected_labels)
            all_scores.append(scores)
            scene = video_id.partition("_")[0] if "_" in video_id else "all"
            scene_results.setdefault(scene, []).append((selected_labels, scores))
            if number in plot_indices:
                filename = f"scores_{video_id}.png"
                plot_scores(indices, scores, labels, video_id, args.output_dir / filename)
                artifacts.append(filename)
            if example is not None:
                filename = f"example_{video_id}.png"
                save_example(example, mode, video_id, indices[0], args.output_dir / filename)
                artifacts.append(filename)
            print(f"[{number + 1}/{len(videos)}] {video_id}: {len(indices)} scored frames", flush=True)

    labels = np.concatenate(all_labels)
    scores = np.concatenate(all_scores)
    auc = binary_auc(labels, scores)
    scene_auc = {}
    for scene, items in scene_results.items():
        scene_labels, scene_scores = zip(*items)
        scene_auc[scene] = binary_auc(np.concatenate(scene_labels), np.concatenate(scene_scores))
    valid_scene_auc = [score for score in scene_auc.values() if score is not None]
    if auc is not None:
        plot_roc(labels, scores, auc, args.output_dir / "roc.png")
        artifacts.append("roc.png")
    candidate_windows = sum(len(paths) - window_size + 1 for _, paths, _ in videos)
    scored_windows_per_second = len(labels) / scoring_seconds
    metrics = {
        "mode": mode,
        "device": str(device),
        "precision": precision,
        "checkpoint": None if baseline else str(args.checkpoint),
        "baseline": baseline,
        "data_dir": str(args.data_dir),
        "auc": auc,
        "scene_auc": scene_auc,
        "scene_macro_auc": float(np.mean(valid_scene_auc)) if valid_scene_auc else None,
        "video_count": len(videos),
        "video_ids": [video_id for video_id, _, _ in videos],
        "scored_frames": len(labels),
        "candidate_windows": candidate_windows,
        "total_frames": sum(len(paths) for _, paths, _ in videos),
        "positive_frames": int(labels.sum()),
        "clip_length": CLIP_LENGTH,
        "stride": args.stride,
        "max_windows_per_video": args.max_windows_per_video,
        "pilot_windows_per_video": pilot_windows,
        "frame_indexing": "zero-based, first frame for recon, next frame for pred",
        "score_normalization": "per-video inverse min-max PSNR over the scored windows",
        "mse": "FP32 mean squared error over the scored window (recon) or next frame (pred)",
        "frame_mse": "FP32 mean squared error at the aligned frame index",
        "scoring_seconds": round(scoring_seconds, 3),
        "scored_windows_per_second": round(scored_windows_per_second, 3),
        "estimated_full_scoring_seconds": round(candidate_windows / scored_windows_per_second, 3),
        "seconds": round(perf_counter() - start_time, 3),
        "artifacts": artifacts,
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    message = f"ROC-AUC: {auc:.6f}" if auc is not None else "ROC-AUC unavailable: scored labels have only one class"
    print(f"{message}. Results: {args.output_dir}")
    return metrics


def binary_auc(labels, scores):
    return float(roc_auc_score(labels, scores)) if np.unique(labels).size == 2 else None


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--label-dir", type=Path, required=True)
    predictor = parser.add_mutually_exclusive_group(required=True)
    predictor.add_argument("--checkpoint", type=Path)
    predictor.add_argument("--baseline", choices=("previous-frame",),
                           help="predict the next frame by copying the last frame in the input clip")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("recon", "pred"),
                        help="defaults to the checkpoint mode, or pred for the previous-frame baseline")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--precision", choices=PRECISIONS, default="fp32", help="CUDA AMP is opt-in")
    parser.add_argument("--batch-size", type=positive_int, default=1, help="number of windows per model call")
    parser.add_argument("--stride", type=positive_int, default=1, help="stride between window starts")
    parser.add_argument("--threads", type=positive_int, default=4)
    parser.add_argument("--video-id", action="append", help="evaluate only this video ID (repeatable)")
    window_limit = parser.add_mutually_exclusive_group()
    window_limit.add_argument("--max-windows-per-video", type=positive_int, help="use only the first N windows")
    window_limit.add_argument("--pilot-windows-per-video", type=positive_int,
                              help="score at most N evenly spaced windows in each video")
    parser.add_argument("--plot-videos", type=int, default=3, help="maximum number of score timeline plots")
    parser.add_argument("--visuals", type=int, default=1, help="maximum number of frame comparison images")
    args = parser.parse_args()
    if min(args.plot_videos, args.visuals) < 0:
        parser.error("--plot-videos and --visuals must be non-negative")
    try:
        evaluate(args)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
