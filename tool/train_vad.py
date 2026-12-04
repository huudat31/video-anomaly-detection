"""Train a reproduction run with the author's encoder, clustering, and decoder."""
import argparse
from contextlib import nullcontext
import csv
import hashlib
import itertools
import json
import math
import os
import subprocess
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from dataset.vad_frames import TrainingClips
from model.backbone import build_model


BATCH_NORM_LAYERS = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("recon", "pred"), required=True)
    parser.add_argument("--clustering", choices=("none", "feature", "dual"), default="dual")
    parser.add_argument("--branches", choices=("swin", "i3d", "both"), default="both")
    parser.add_argument("--loss-profile", choices=("source", "paper", "balanced"), default="source")
    parser.add_argument("--depths", type=positive_int, nargs=2, metavar=("FIRST", "SECOND"))
    parser.add_argument("--feature-centers", type=positive_int, default=1024)
    parser.add_argument("--spatial-centers", type=positive_int, default=128)
    parser.add_argument("--feature-query", choices=("replace", "loss-only", "blend"), default="replace")
    parser.add_argument("--query-weight", type=float, default=0.5, help="Centroid weight for blend queries.")
    parser.add_argument("--prediction-head", choices=("direct", "residual"), default="direct")
    parser.add_argument("--feature-loss-weight", type=float, default=1.0)
    parser.add_argument("--spatial-loss-weight", type=float, default=1.0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=positive_int, default=1)
    parser.add_argument("--stop-after-epoch", type=positive_int,
                        help="Save a resumable checkpoint at this epoch without shortening the LR schedule.")
    parser.add_argument("--warmup-epochs", type=int, default=0,
                        help="Train clustering with detached encoder features before joint training.")
    parser.add_argument("--max-steps-per-epoch", type=positive_int)
    parser.add_argument("--batch-size", type=positive_int, default=1)
    parser.add_argument("--accumulate-steps", type=positive_int, default=1,
                        help="Micro-batches per optimizer update, supported with the balanced loss.")
    parser.add_argument("--fixed-clips", type=positive_int,
                        help="Use the same seeded subset of this size for every epoch, for overfit tests.")
    parser.add_argument("--stride", type=positive_int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--threads", type=positive_int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--weight-decay", type=float, default=0.02)
    parser.add_argument("--optimizer", choices=("adam", "adamw"), default="adam")
    parser.add_argument("--freeze-bn-affine", action="store_true",
                        help="Freeze BatchNorm weight and bias as well as the always-frozen running statistics.")
    parser.add_argument("--amp", action="store_true", help="Use CUDA float16 autocast and gradient scaling.")
    parser.add_argument("--grad-clip", type=float, help="Optional maximum gradient norm.")
    parser.add_argument("--log-every", type=positive_int, default=20)
    parser.add_argument("--log-steps", action="store_true",
                        help="Save optimizer-update losses and pre-clip gradient norms to step_history.csv.")
    parser.add_argument("--save-training-state", action="store_true",
                        help="Put optimizer and scheduler state in last.pth for resuming.")
    parser.add_argument("--resume", action="store_true",
                        help="Resume last.pth in the output directory using the same training configuration.")
    args = parser.parse_args()
    if not 0 <= args.warmup_epochs < args.epochs:
        parser.error("--warmup-epochs must be nonnegative and below --epochs")
    if args.warmup_epochs and args.clustering == "none":
        parser.error("--warmup-epochs requires clustering")
    if args.num_workers < 0:
        parser.error("--num-workers cannot be negative")
    scalars = (args.lr, args.min_lr, args.weight_decay)
    if (not all(map(math.isfinite, scalars)) or not 0 <= args.min_lr <= args.lr
            or args.lr <= 0 or args.weight_decay < 0):
        parser.error("require finite 0 <= min LR <= LR, positive LR, and nonnegative weight decay")
    if args.grad_clip is not None and (not math.isfinite(args.grad_clip) or args.grad_clip <= 0):
        parser.error("--grad-clip must be finite and positive")
    if args.stop_after_epoch is not None and args.stop_after_epoch > args.epochs:
        parser.error("--stop-after-epoch must be at most --epochs")
    if args.accumulate_steps > 1 and args.loss_profile != "balanced":
        parser.error("--accumulate-steps > 1 requires the batch-mean balanced loss profile")
    if args.prediction_head == "residual" and args.mode != "pred":
        parser.error("--prediction-head residual requires --mode pred")
    if not 0 <= args.query_weight <= 1:
        parser.error("--query-weight must be between 0 and 1")
    weights = (args.feature_loss_weight, args.spatial_loss_weight)
    if not all(math.isfinite(weight) and weight >= 0 for weight in weights):
        parser.error("clustering loss weights must be finite and nonnegative")
    if args.depths is None:
        args.depths = [3, 6] if args.loss_profile == "source" else [6, 6]
    return args


def make_config(args, dataset):
    config = {
        "data_dir": str(args.data_dir.resolve()),
        "mode": args.mode,
        "clustering": args.clustering,
        "branches": args.branches,
        "loss_profile": args.loss_profile,
        "depths": args.depths,
        "feature_centers": args.feature_centers,
        "spatial_centers": args.spatial_centers,
        "patch_size": [2, 4, 4],
        "image_size": [224, 224],
        "epochs": args.epochs,
        "warmup_epochs": args.warmup_epochs,
        "batch_size": args.batch_size,
        "max_steps_per_epoch": args.max_steps_per_epoch,
        "stride": args.stride,
        "num_train_clips": len(dataset),
        "seed": args.seed,
        "lr": args.lr,
        "min_lr": args.min_lr,
        "weight_decay": args.weight_decay,
        "grad_clip": args.grad_clip,
        "cpu_backend": "native" if torch.device(args.device).type == "cpu" else None,
    }
    defaults = {
        "feature_query": "replace", "prediction_head": "direct",
        "feature_loss_weight": 1.0, "spatial_loss_weight": 1.0,
        "optimizer": "adam", "freeze_bn_affine": False, "amp": False,
        "accumulate_steps": 1, "fixed_clips": None,
    }
    for name, default in defaults.items():
        value = getattr(args, name)
        if value != default:
            config[name] = value
    if args.feature_query == "blend":
        config["query_weight"] = args.query_weight
    return config


def write_checkpoint(path, state):
    with NamedTemporaryFile(dir=path.parent, suffix=".pth.tmp", delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        torch.save(state, temp_path)
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def write_history(path, history):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=history[0])
        writer.writeheader()
        writer.writerows(history)


def training_provenance(device):
    root = Path(__file__).resolve().parents[1]
    training_sources = (
        "tool/train_vad.py", "dataset/vad_frames.py", "model/backbone.py", "model/cluster.py",
        "model/I3D.py", "model/swin_transformer.py", "model/swin_decoder_predict.py",
    )
    fingerprint = hashlib.sha256()
    for filename in training_sources:
        fingerprint.update(filename.encode("utf-8") + b"\x00")
        fingerprint.update((root / filename).read_bytes())
    try:
        git_commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True,
            timeout=2, check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        git_commit = None
    return {
        "pytorch": str(torch.__version__), "cuda": torch.version.cuda, "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "git_commit": git_commit, "source_sha256": fingerprint.hexdigest(),
    }


def progress_from_history(history, step_history, args):
    accumulation = args.accumulate_steps
    attempts = sum((epoch["steps"] + accumulation - 1) // accumulation for epoch in history)
    optimizer_steps = attempts
    if args.amp:
        # Older AMP checkpoints only recorded skipped updates when step logging was on.
        optimizer_steps = (sum(row["optimizer_updated"] for row in step_history)
                           if len(step_history) == attempts else None)
    return {
        "epoch": len(history), "global_micro_batches": sum(epoch["steps"] for epoch in history),
        "global_optimizer_attempts": attempts, "global_optimizer_steps": optimizer_steps,
    }


def freeze_batch_norm_affine(model):
    for module in model.modules():
        if isinstance(module, BATCH_NORM_LAYERS) and module.affine:
            module.weight.requires_grad_(False)
            module.bias.requires_grad_(False)


def training_losses(model, clip, args):
    inputs = clip[:, :, :4]
    target = clip[:, :, 4:5] if args.mode == "pred" else inputs
    output, feature_loss, spatial_loss, *_ = model(inputs)
    if output.shape != target.shape:
        raise RuntimeError(f"Output shape {output.shape} differs from target {target.shape}")
    error = output - target
    if args.loss_profile == "balanced":
        pixel_loss = error.float().square().mean()
    else:
        pixel_loss = torch.norm(error.square() if args.loss_profile == "source" else error)
    feature_loss = pixel_loss.new_zeros(()) if feature_loss is None else feature_loss
    spatial_loss = pixel_loss.new_zeros(()) if spatial_loss is None else spatial_loss
    loss = pixel_loss + args.feature_loss_weight * feature_loss + args.spatial_loss_weight * spatial_loss
    return loss, pixel_loss, feature_loss, spatial_loss


def update_parameters(model, optimizer, scaler, args):
    grad_norm = None
    if args.grad_clip is not None or args.log_steps:
        scaler.unscale_(optimizer)
        parameters = [parameter for parameter in model.parameters() if parameter.grad is not None]
        if args.grad_clip is not None:
            grad_norm = nn.utils.clip_grad_norm_(
                parameters, args.grad_clip, error_if_nonfinite=not args.amp,
            )
        elif parameters:
            norms = [torch.linalg.vector_norm(parameter.grad.detach()) for parameter in parameters]
            grad_norm = torch.linalg.vector_norm(torch.stack(norms))

    previous_scale = scaler.get_scale() if args.amp else None
    scaler.step(optimizer)
    scaler.update()
    updated = previous_scale is None or scaler.get_scale() >= previous_scale
    return grad_norm, updated


def run_epoch(model, loader, optimizer, scaler, args, device, epoch):
    model.train()
    # The running statistics stay fixed regardless of whether affine weights are trainable.
    for module in model.modules():
        if isinstance(module, BATCH_NORM_LAYERS):
            module.eval()
    if epoch >= args.warmup_epochs and args.clustering != "none":
        model.encoder_compatness()

    total_steps = min(len(loader), args.max_steps_per_epoch or len(loader))
    totals = torch.zeros(4, dtype=torch.float64)
    seen = 0
    start = time.perf_counter()
    batches = itertools.islice(loader, total_steps)
    step = updates = successful_updates = 0
    step_history = []
    while group := tuple(itertools.islice(batches, args.accumulate_steps)):
        optimizer.zero_grad(set_to_none=True)
        group_size = sum(clip.shape[0] for clip in group)
        group_losses = torch.zeros_like(totals)
        for clip in group:
            step += 1
            clip = clip.to(device, non_blocking=device.type == "cuda")
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=args.amp):
                losses = training_losses(model, clip, args)
                loss = losses[0]
            if not torch.isfinite(loss).item():
                raise FloatingPointError(f"Non-finite loss at epoch {epoch + 1}, step {step}")
            batch_size = clip.shape[0]
            # The balanced per-clip means add across micro-batches, including a shorter final batch.
            scaler.scale(loss * (batch_size / group_size)).backward()
            group_losses += torch.stack(losses).detach().cpu() * batch_size
            if step == 1 or step % args.log_every == 0 or step == total_steps:
                print(f"Epoch {epoch + 1}/{args.epochs} | step {step}/{total_steps} "
                      f"| loss {loss.item():.4f}", flush=True)

        grad_norm, updated = update_parameters(model, optimizer, scaler, args)
        updates += 1
        successful_updates += int(updated)
        totals += group_losses
        seen += group_size
        if args.log_steps:
            loss, pixel, feature, spatial = (group_losses / group_size).tolist()
            step_history.append({
                "epoch": epoch + 1, "update": updates, "last_batch": step, "clips": group_size,
                "loss": loss, "pixel_loss": pixel, "feature_loss": feature, "spatial_loss": spatial,
                "grad_norm": grad_norm.item() if grad_norm is not None else 0.0,
                "optimizer_updated": updated, "lr": optimizer.param_groups[0]["lr"],
            })

    loss, pixel, feature, spatial = (totals / seen).tolist()
    summary = {
        "epoch": epoch + 1, "steps": total_steps, "clips": seen,
        "loss": loss, "pixel_loss": pixel, "feature_loss": feature, "spatial_loss": spatial,
        "lr": optimizer.param_groups[0]["lr"], "seconds": time.perf_counter() - start,
    }
    return summary, step_history, updates, successful_updates


def train(args):
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Use --device cpu on this machine.")
    if args.amp and device.type != "cuda":
        raise ValueError("--amp requires a CUDA device.")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)

    dataset = TrainingClips(args.data_dir, 5 if args.mode == "pred" else 4, args.stride)
    if args.fixed_clips is not None:
        if args.fixed_clips > len(dataset):
            raise ValueError(f"--fixed-clips exceeds the {len(dataset)} available clips")
        order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(args.seed))
        dataset = Subset(dataset, order[:args.fixed_clips].tolist())
    config = make_config(args, dataset)
    model = build_model(config).to(device)
    model.cluster_on()
    if args.freeze_bn_affine:
        freeze_batch_norm_affine(model)
    optimizer_class = torch.optim.AdamW if args.optimizer == "adamw" else torch.optim.Adam
    optimizer = optimizer_class(
        (param for param in model.parameters() if param.requires_grad),
        lr=args.lr, weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.min_lr,
    )
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)
    generator = torch.Generator()
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, generator=generator,
        pin_memory=device.type == "cuda", num_workers=args.num_workers,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    destination = args.output_dir / "last.pth"
    history = []
    step_history = []
    saved_progress = None
    end_epoch = args.stop_after_epoch or args.epochs
    if end_epoch < args.epochs:
        args.save_training_state = True
    if args.resume:
        resume = torch.load(destination, map_location="cpu", weights_only=True)
        if "optimizer" not in resume:
            raise ValueError("Checkpoint needs optimizer state. Start with --save-training-state.")
        saved_config = dict(resume["config"])
        saved_config.setdefault("grad_clip", None)
        saved_config.setdefault("cpu_backend", config["cpu_backend"])
        if config != saved_config:
            raise ValueError("Training configuration differs from the saved run.")
        model.load_state_dict(resume["model"])
        optimizer.load_state_dict(resume["optimizer"])
        scheduler.load_state_dict(resume["scheduler"])
        if args.amp:
            scaler.load_state_dict(resume["scaler"])
        history = resume["history"]
        step_history = resume.get("step_history", [])
        saved_progress = resume.get("progress")
        args.log_steps = args.log_steps or "step_history" in resume
        args.save_training_state = True
    elif destination.exists():
        raise FileExistsError(f"Checkpoint already exists: {destination}. Use a new output directory.")

    config_path = args.output_dir / "config.json"
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    progress = dict(saved_progress) if saved_progress is not None else progress_from_history(history, step_history, args)
    provenance = training_provenance(device)

    print(f"{len(dataset)} training clips | {device} | {args.mode} | {args.clustering}", flush=True)
    for epoch in range(len(history), end_epoch):
        generator.manual_seed(args.seed + epoch)
        torch.manual_seed(args.seed + epoch)
        # The legacy PyTorch CPU build produced unstable 3D model gradients with oneDNN.
        backend = torch.backends.mkldnn.flags(enabled=False) if device.type == "cpu" else nullcontext()
        with backend:
            epoch_summary, epoch_steps, attempts, updates = run_epoch(model, loader, optimizer, scaler, args, device, epoch)
        history.append(epoch_summary)
        step_history.extend(epoch_steps)
        progress["epoch"] = epoch_summary["epoch"]
        progress["global_micro_batches"] += epoch_summary["steps"]
        progress["global_optimizer_attempts"] += attempts
        if progress["global_optimizer_steps"] is not None:
            progress["global_optimizer_steps"] += updates
        scheduler.step()
        state = {
            "config": config, "model": model.state_dict(),
            "compactness": model.isCompactness, "history": history,
            "progress": progress, "provenance": provenance,
        }
        if args.save_training_state:
            state.update(optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict())
            if args.amp:
                state["scaler"] = scaler.state_dict()
        if args.log_steps:
            state["step_history"] = step_history
        write_checkpoint(destination, state)
        (args.output_dir / "provenance.json").write_text(
            json.dumps({"progress": progress, **provenance}, indent=2) + "\n", encoding="utf-8",
        )
        write_history(args.output_dir / "history.csv", history)
        if step_history:
            write_history(args.output_dir / "step_history.csv", step_history)
        print(f"Epoch {epoch + 1} saved in {history[-1]['seconds']:.1f}s → {destination}", flush=True)

    if history:
        write_history(args.output_dir / "history.csv", history)
    if step_history:
        write_history(args.output_dir / "step_history.csv", step_history)


if __name__ == "__main__":
    train(parse_args())
