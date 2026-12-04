"""Run Recon, Pred, or ShanghaiTech ablations and assemble their results."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys


EPOCHS = {"ped2": 60, "avenue": 60, "shanghaitech": 80}
PAPER_AUC = {
    "ped2": {"recon": 0.908, "pred": 0.922},
    "avenue": {"recon": 0.831, "pred": 0.862},
    "shanghaitech": {"recon": 0.733, "pred": 0.7376},
}
PAPER_COMPONENT_AUC = dict(swin=0.699, i3d=0.689, swin_i3d=0.725, feature=0.733, dual=0.737)
PAPER_CENTROID_AUC = {
    "feature_64": 0.661, "feature_128": 0.701, "feature_512": 0.724, "feature_1024": 0.737,
    "spatial_16": 0.729, "spatial_32": 0.731, "spatial_64": 0.7371, "spatial_128": 0.7376,
}


def experiments(suite):
    if suite == "main":
        return [
            (mode, ["--mode", mode], mode)
            for mode in ("recon", "pred")
        ]
    if suite == "components":
        return [
            (name, ["--mode", "pred", "--branches", branches, "--clustering", clustering], "pred")
            for name, branches, clustering in (
                ("swin", "swin", "none"),
                ("i3d", "i3d", "none"),
                ("swin_i3d", "both", "none"),
                ("feature", "both", "feature"),
                ("dual", "both", "dual"),
            )
        ]
    return [
        (f"{branch}_{count}", [
            "--mode", "pred", "--clustering", "dual",
            f"--{branch}-centers", str(count),
        ], "pred")
        for branch, counts in (("feature", (64, 128, 512, 1024)), ("spatial", (16, 32, 64, 128)))
        for count in counts
    ]


def published_auc(dataset, suite, experiment):
    if suite == "main":
        return PAPER_AUC[dataset][experiment]
    if dataset == "shanghaitech":
        scores = PAPER_COMPONENT_AUC if suite == "components" else PAPER_CENTROID_AUC
        return scores[experiment]
    return None


def completed_training(output, epochs):
    history = output / "history.csv"
    if not (output / "last.pth").is_file() or not history.is_file():
        return False
    with history.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    return len(rows) == epochs and int(rows[-1]["epoch"]) == epochs


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("main", "components", "centroids"), default="main")
    parser.add_argument("--datasets", nargs="+", choices=tuple(EPOCHS))
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--loss-profile", choices=("source", "paper"), default="paper")
    parser.add_argument("--epochs", type=int, help="override the dataset's paper epoch count")
    parser.add_argument("--warmup-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=1)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps-per-epoch", type=int)
    parser.add_argument("--eval-stride", type=int, default=1)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--grad-clip", type=float)
    parser.add_argument("--save-training-state", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Resume using the same suite options.")
    args = parser.parse_args()
    datasets = args.datasets or (list(EPOCHS) if args.suite == "main" else ["shanghaitech"])
    if len(set(datasets)) != len(datasets):
        parser.error("--datasets must not repeat a dataset")
    for dataset in datasets:
        epochs = args.epochs if args.epochs is not None else EPOCHS[dataset]
        if not 0 <= args.warmup_epochs < epochs:
            parser.error("--warmup-epochs must be nonnegative and below the number of epochs")
        root = args.data_root / dataset
        for split in ("train", "test", "labels"):
            if not (root / split).is_dir():
                parser.error(f"Prepare {root / split} before running this suite")

    args.output_root.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_root / "summary.csv"
    plan_path = args.output_root / "plan.json"
    plan = {key: value for key, value in vars(args).items() if key not in {"output_root", "resume"}}
    plan.update(data_root=str(args.data_root.resolve()), datasets=datasets)
    if args.resume:
        if not plan_path.is_file() or plan != json.loads(plan_path.read_text(encoding="utf-8")):
            parser.error("Resume requires the same options as the existing plan.json.")
    elif plan_path.exists() or summary_path.exists():
        parser.error(f"Run already exists in {args.output_root}. Use --resume or a new output root.")
    else:
        plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    rows = []
    for dataset in datasets:
        root = args.data_root / dataset
        epochs = args.epochs if args.epochs is not None else EPOCHS[dataset]
        for experiment, options, mode in experiments(args.suite):
            output = args.output_root / dataset / experiment
            warmup = 0 if "none" in options else args.warmup_epochs
            train = [
                sys.executable, "-u", "-m", "tool.train_vad",
                "--data-dir", str(root / "train"), "--output-dir", str(output),
                "--device", args.device, "--loss-profile", args.loss_profile,
                "--epochs", str(epochs), "--warmup-epochs", str(warmup),
                "--batch-size", str(args.batch_size), "--threads", str(args.threads),
                "--seed", str(args.seed), "--lr", str(args.lr), "--min-lr", str(args.min_lr), *options,
            ]
            if args.grad_clip is not None:
                train += ["--grad-clip", str(args.grad_clip)]
            if args.max_steps_per_epoch is not None:
                train += ["--max-steps-per-epoch", str(args.max_steps_per_epoch)]
            if args.save_training_state:
                train.append("--save-training-state")
            metrics_path = output / "eval" / "metrics.json"
            if not (args.resume and metrics_path.is_file()):
                if not (args.resume and completed_training(output, epochs)):
                    if args.resume and (output / "last.pth").is_file():
                        train.append("--resume")
                    subprocess.run(train, check=True)
                subprocess.run([
                    sys.executable, "-u", "-m", "tool.evaluate_vad",
                    "--data-dir", str(root / "test"), "--label-dir", str(root / "labels"),
                    "--checkpoint", str(output / "last.pth"), "--output-dir", str(output / "eval"),
                    "--device", args.device, "--batch-size", str(args.eval_batch_size),
                    "--threads", str(args.threads), "--stride", str(args.eval_stride),
                ], check=True)
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            rows.append({
                "dataset": dataset, "experiment": experiment, "mode": mode,
                "auc": metrics["auc"],
                "paper_auc": published_auc(dataset, args.suite, experiment),
                "epochs": epochs, "max_steps_per_epoch": args.max_steps_per_epoch,
                "scored_frames": metrics["scored_frames"], "eval_stride": args.eval_stride,
                "results": str(output / "eval"),
            })
            with summary_path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)
    print(f"Results table: {summary_path}")


if __name__ == "__main__":
    run()
