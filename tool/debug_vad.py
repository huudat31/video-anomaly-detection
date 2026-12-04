"""Inspect output variation, clustering assignments, and loss gradients on a few clips."""

import argparse
from contextlib import ExitStack, nullcontext
from itertools import combinations, islice
import json
import math
from pathlib import Path

import torch

from dataset.vad_frames import frame_paths, read_frames
from model.backbone import build_model
from tool.evaluate_vad import load_model


def mean_token_std(tokens):
    """Average the standard deviation over positions for each feature."""
    return tokens.float().std(dim=-2, unbiased=False).mean().item()


def assignment_stats(weights):
    probabilities = weights.detach().float().reshape(-1, weights.shape[-1])
    probability, center = probabilities.max(dim=1)
    entropy = -(probabilities * probabilities.clamp_min(1e-30).log()).sum(dim=1)
    return {
        "mean_top1_probability": probability.mean().item(),
        "effective_centers_per_token": min(weights.shape[-1], entropy.mean().exp().item()),
        "distinct_top1_centers": center.unique().numel(),
    }


def spatial_std(video):
    return video.flatten(-2).std(dim=-1, unbiased=False).mean().item()


def mean_pairwise_rmse(videos):
    distances = [(left - right).square().mean().sqrt().item()
                 for left, right in combinations(videos, 2)]
    return sum(distances) / len(distances) if distances else None


def split_clip(clip, mode):
    inputs = clip[:, :, :4]
    target = clip[:, :, 4:5] if mode == "pred" else inputs
    return inputs, target


def register_observers(model, stack, stats, winners):
    def encoder_hook(_module, _inputs, outputs):
        latent = outputs[0]
        stats["encoder_shape"] = list(latent.shape)
        tokens = latent.flatten(2).transpose(1, 2)
        stats["encoder_token_std"] = mean_token_std(tokens)

    def feature_hook(_module, _inputs, outputs):
        _, weights, _, latent, features, center = outputs
        stats["feature"] = assignment_stats(weights)
        stats["normalized_encoder_token_std"] = mean_token_std(features)
        stats["centroid_latent_token_std"] = mean_token_std(latent.flatten(1, 3))
        winners.update(center.unique().tolist())

    def spatial_hook(_module, _inputs, outputs):
        _, weights, _, _ = outputs
        # Each channel has its own center indices, so count winners within that channel.
        center = weights.argmax(dim=-1).transpose(1, 2)
        stats["spatial"] = assignment_stats(weights)
        stats["spatial"].pop("distinct_top1_centers")
        counts = [channel.unique().numel() for channel in center.transpose(0, 1)]
        stats["spatial"]["mean_distinct_top1_centers_per_channel"] = sum(counts) / len(counts)

    for module, callback in (
        (model.encoder, encoder_hook),
        (model.cluster1, feature_hook),
        (model.space_cluster, spatial_hook),
    ):
        stack.callback(module.register_forward_hook(callback).remove)


@torch.inference_mode()
def probe_clips(model, clips, *, mode, bypass_clustering=False):
    rows, outputs, targets, bypass = [], [], [], []
    feature_winners = set()
    for video, start, clip in clips:
        inputs, target = split_clip(clip, mode)
        stats = {"video": video, "start": start, "input_shape": list(inputs.shape)}
        with ExitStack() as stack:
            register_observers(model, stack, stats, feature_winners)
            output, feature_loss, spatial_loss, *_ = model(inputs)
        if output.shape != target.shape:
            raise ValueError(f"Output shape {tuple(output.shape)} differs from target {tuple(target.shape)}")
        mse = (output - target).square().mean()
        stats.update(
            output_shape=list(output.shape),
            psnr=(-10 * mse.clamp_min(1e-12).log10()).item(),
            output_mean=output.mean().item(),
            output_spatial_std=spatial_std(output),
            target_spatial_std=spatial_std(target),
            feature_loss=None if feature_loss is None else feature_loss.item(),
            spatial_loss=None if spatial_loss is None else spatial_loss.item(),
        )
        if bypass_clustering:
            clustered = model.iscluster
            try:
                model.iscluster = False
                unclustered, *_ = model(inputs)
            finally:
                model.iscluster = clustered
            stats["bypass_output_spatial_std"] = spatial_std(unclustered)
            bypass.append(unclustered.cpu())
        rows.append(stats)
        outputs.append(output.cpu())
        targets.append(target.cpu())

    variation = {
        "output_pairwise_rmse": mean_pairwise_rmse(outputs),
        "target_pairwise_rmse": mean_pairwise_rmse(targets),
        "distinct_feature_top1_centers": len(feature_winners) if feature_winners else None,
    }
    if bypass_clustering:
        variation["bypass_output_pairwise_rmse"] = mean_pairwise_rmse(bypass)
    return {"clips": rows, "variation": variation}


def gradient_group(name):
    module = name.split(".", 1)[0]
    if module in ("cluster1", "space_cluster"):
        entry = "centers" if name.endswith("cluster_center") else "normalization"
        return f"{module}_{entry}"
    return module


def loss_gradients(model, clip, mode):
    inputs, target = split_clip(clip, mode)
    output, feature, spatial, *_ = model(inputs)
    error = output - target
    if model.loss_profile == "source":
        pixel = error.square().norm()
    elif model.loss_profile == "balanced":
        pixel = error.float().square().mean()
    else:
        pixel = error.norm()
    losses = {name: loss for name, loss in
              {"pixel": pixel, "feature": feature, "spatial": spatial}.items()
              if loss is not None and loss.requires_grad}
    names, parameters = zip(*((name, param) for name, param in model.named_parameters()
                              if param.requires_grad))
    groups = tuple(dict.fromkeys(map(gradient_group, names)))

    report = {}
    for index, (kind, loss) in enumerate(losses.items(), start=1):
        gradients = torch.autograd.grad(
            loss, parameters, allow_unused=True, retain_graph=index < len(losses),
        )
        group_norms = dict.fromkeys(groups)
        for name, grad in zip(names, gradients):
            if grad is not None:
                group = gradient_group(name)
                squared_norm = grad.detach().float().norm().item() ** 2
                group_norms[group] = (group_norms[group] or 0.0) + squared_norm
        report[kind] = {
            "loss": loss.item(),
            "grad_l2_by_group": {
                group: None if norm is None else math.sqrt(norm)
                for group, norm in group_norms.items()
            },
        }
    return report


def selected_clips(args, mode, device):
    video_dirs = [args.data_dir / name for name in args.video_id or ()]
    if not video_dirs:
        video_dirs = sorted(path for path in args.data_dir.iterdir() if path.is_dir())
    frame_count = 5 if mode == "pred" else 4
    samples = ((path, start) for start in (args.start or [0]) for path in video_dirs)
    for path, start in islice(samples, args.max_clips):
        paths = frame_paths(path)
        if len(paths) < start + frame_count:
            raise ValueError(f"{path} needs at least {start + frame_count} frames")
        clip = read_frames(paths[start:start + frame_count]).unsqueeze(0).to(device)
        yield path.name, start, clip


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--checkpoint", type=Path, help="Weights to diagnose")
    sources.add_argument("--config", type=Path, help="Build randomly initialized weights from a run config")
    parser.add_argument("--mode", choices=("pred", "recon"),
                        help="Model mode for a checkpoint without config")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--video-id", action="append", help="Select a video directory. Repeatable.")
    parser.add_argument("--start", type=int, action="append", help="Zero-based clip start. Repeatable.")
    parser.add_argument("--max-clips", type=int, default=3)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--phase", choices=("saved", "warmup", "joint"), default="saved")
    parser.add_argument("--gradients", action="store_true", help="Measure one gradient per loss on the first clip")
    parser.add_argument("--bypass-clustering", action="store_true",
                        help="Compare variation with clustering bypassed on the same weights")
    parser.add_argument("--output", type=Path, help="Write JSON report to this path")
    args = parser.parse_args()
    if args.max_clips < 1 or args.threads < 1 or any(start < 0 for start in args.start or ()):
        parser.error("require positive --max-clips and --threads and nonnegative --start")
    return args


def run(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if args.checkpoint:
        model, mode = load_model(args.checkpoint, args.mode, device)
    else:
        config = json.loads(args.config.read_text(encoding="utf-8"))
        mode = config["mode"]
        if args.mode is not None and args.mode != mode:
            raise ValueError(f"Config mode is {mode}, requested {args.mode}")
        model = build_model(config).to(device).eval()
    if args.phase != "saved":
        model.isCompactness = args.phase == "joint"

    clips = list(selected_clips(args, mode, device))
    if not clips:
        raise ValueError(f"No videos found in {args.data_dir}")
    backend = torch.backends.mkldnn.flags(enabled=False) if device.type == "cpu" else nullcontext()
    with backend:
        report = probe_clips(model, clips, mode=mode, bypass_clustering=args.bypass_clustering)
        if args.gradients:
            model.cluster_on()
            report["gradients_first_clip"] = loss_gradients(model, clips[0][2], mode)
    report.update(
        source=str(args.checkpoint or args.config),
        mode=mode,
        compactness=model.isCompactness,
        loss_profile=model.loss_profile,
        device=str(device),
    )
    serialized = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized, encoding="utf-8")
    else:
        print(serialized, end="")


if __name__ == "__main__":
    run(parse_args())
