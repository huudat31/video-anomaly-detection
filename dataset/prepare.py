"""Prepare UCSD Ped2, CUHK Avenue, or ShanghaiTech Campus from extracted data."""

import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from scipy.io import loadmat


IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}
VIDEO_EXTENSIONS = {".avi", ".mkv", ".mov", ".mp4", ".mpg", ".mpeg", ".wmv"}


def ordered_files(folder, extensions):
    files = (
        path for path in folder.iterdir() if path.is_file() and path.suffix.lower() in extensions
    )
    return sorted(files, key=lambda path: [int(s) if s.isdigit() else s for s in re.split(r"(\d+)", path.name)])


def image_clips(folder, name_pattern=None):
    clips = sorted(path for path in folder.iterdir() if path.is_dir())
    if name_pattern:
        clips = [path for path in clips if re.fullmatch(name_pattern, path.name, re.IGNORECASE)]
    return clips


def child_directory(candidates):
    candidates = tuple(candidates)
    for path in candidates:
        if path.is_dir():
            return path
    raise FileNotFoundError("Expected an extracted directory at one of: " + ", ".join(map(str, candidates)))


def write_clip(source, target, resize=None):
    target.mkdir()
    if source.is_dir():
        frames = ordered_files(source, IMAGE_EXTENSIONS)
        for index, frame in enumerate(frames):
            output = target / f"{index:06d}.jpg"
            if resize is None and frame.suffix.lower() in {".jpeg", ".jpg"}:
                shutil.copyfile(frame, output)
            else:
                with Image.open(frame) as image:
                    rgb = image.convert("RGB")
                    if resize is not None:
                        rgb = rgb.resize(resize, Image.Resampling.BILINEAR)
                    rgb.save(output, quality=95)
        count = len(frames)
    else:
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise RuntimeError("FFmpeg is required to extract frames from videos.")
        scale = ["-vf", f"scale={resize[0]}:{resize[1]}:flags=bilinear"] if resize is not None else []
        subprocess.run(
            [
                ffmpeg, "-hide_banner", "-loglevel", "error", "-xerror",
                "-i", str(source), "-map", "0:v:0", "-fps_mode", "passthrough",
                *scale, "-q:v", "2", "-start_number", "0", str(target / "%06d.jpg"),
            ],
            check=True,
        )
        count = sum(1 for _ in target.glob("*.jpg"))
    if not count:
        raise ValueError(f"No frames found in {source}")
    return count


def binary_labels(values, frame_count, source):
    labels = np.atleast_1d(np.squeeze(values))
    if labels.shape != (frame_count,) or not np.isin(labels, (0, 1)).all():
        raise ValueError(f"{source}: expected {frame_count} binary frame labels, got {labels.shape}")
    return labels.astype(np.uint8)


def numbered_frames(folder):
    paths = ordered_files(folder, IMAGE_EXTENSIONS)
    numbers = []
    for path in paths:
        match = re.search(r"\d+$", path.stem)
        if not match:
            raise ValueError(f"{path}: expected a numerical frame suffix")
        numbers.append(int(match.group()))
    if not numbers or numbers[0] not in (0, 1) or numbers != list(range(numbers[0], numbers[0] + len(numbers))):
        raise ValueError(f"{folder}: expected a continuous frame sequence starting at 0 or 1")
    return paths


def ped2_annotations(path):
    intervals = {}
    for array_id, cell_id, indexes in re.findall(
        r"(?:\(\s*(\d+)\s*\)|\{\s*(\d+|end\s*\+\s*1)\s*\})"
        r"\s*\.\s*gt_frame\s*=\s*\[([^\]]*)\]",
        path.read_text(),
    ):
        identifier = array_id or cell_id
        clip_id = max(intervals, default=0) + 1 if identifier.startswith("end") else int(identifier)
        if clip_id in intervals:
            raise ValueError(f"{path}: duplicate ground truth for clip {clip_id}")
        bounds = []
        for item in re.split(r"[\s,;]+", indexes.replace("...", "").strip()):
            if item:
                start, *end = map(int, item.split(":"))
                if len(end) > 1:
                    raise ValueError(f"{path}: unsupported MATLAB interval {item!r}")
                bounds.append((start, end[0] if end else start))
        intervals[clip_id] = bounds
    if not intervals:
        raise ValueError(f"{path}: no MATLAB gt_frame entries found")
    return intervals


def ped2_layout(source, labels_path):
    root = next(
        (
            path
            for path in (source, source / "UCSDped2", source / "UCSD_Anomaly_Dataset.v1p2" / "UCSDped2")
            if (path / "Train").is_dir() and (path / "Test").is_dir()
        ),
        None,
    )
    if root is None:
        raise FileNotFoundError(f"{source}: locate the extracted UCSDped2 directory with Train and Test")
    train = image_clips(root / "Train", r"Train\d+")
    test = image_clips(root / "Test", r"Test\d+")
    for clip in train + test:
        numbered_frames(clip)
    annotations = labels_path or root / "Test"
    mat_file = annotations if annotations.is_file() else annotations / "UCSDped2.m"
    intervals = ped2_annotations(mat_file) if mat_file.is_file() else None

    def labels(clip, count):
        npy = annotations / f"{clip.name}.npy"
        if npy.is_file():
            return binary_labels(np.load(npy, allow_pickle=False), count, npy)
        if intervals is not None:
            clip_id = int(re.search(r"\d+$", clip.name).group())
            if clip_id not in intervals:
                raise ValueError(f"{mat_file}: missing ground truth for {clip.name}")
            values = np.zeros(count, dtype=np.uint8)
            for start, end in intervals[clip_id]:
                if not 1 <= start <= end <= count:
                    raise ValueError(f"{mat_file}: range {start}:{end} outside {clip.name}'s {count} frames")
                values[start - 1:end] = 1
            return values
        mask_dir = annotations / f"{clip.name}_gt"
        masks = numbered_frames(mask_dir)
        if len(masks) != count:
            raise ValueError(f"{mask_dir}: expected {count} per-frame masks, found {len(masks)}")
        return np.array([mask_nonempty(mask) for mask in masks], dtype=np.uint8)

    return train, test, labels


def mask_nonempty(mask):
    with Image.open(mask) as image:
        return bool(np.asanyarray(image).any())


def avenue_layout(source, labels_path):
    roots = (source, source / "Avenue Dataset")
    train_dir = child_directory(root / "training_videos" for root in roots)
    test_dir = child_directory(root / "testing_videos" for root in roots)
    labels_dir = child_directory(
        path
        for root in ([labels_path] if labels_path else [source, *roots[1:]])
        for path in (
            root / "ground_truth_demo" / "testing_label_mask",
            root / "testing_label_mask",
            root / "testing_label",
            root,
        )
        if path.is_dir() and (any(path.glob("*.mat")) or any(path.glob("*.npy")))
    )

    def labels(clip, count):
        clip_id = int(clip.stem)
        stems = {clip.stem, str(clip_id), f"{clip_id:02d}"}
        stems |= {f"{stem}_label" for stem in stems}
        stems |= {f"vol{clip_id}", f"vol{clip_id:02d}"}
        paths = sorted(
            path for path in labels_dir.iterdir()
            if path.stem in stems and path.suffix in {".mat", ".npy"}
        )
        if len(paths) != 1:
            raise ValueError(f"{labels_dir}: expected one annotation for {clip.name}, found {paths}")
        path = paths[0]
        if path.suffix == ".npy":
            return binary_labels(np.load(path, allow_pickle=False), count, path)
        annotation = loadmat(path)
        if "frame_label" in annotation:
            return binary_labels(annotation["frame_label"], count, path)
        if "volLabel" not in annotation:
            raise ValueError(f"{path}: expected frame_label or volLabel")
        masks = annotation["volLabel"]
        if masks.dtype == object and masks.size == count:
            values = [np.any(mask) for mask in masks.flat]
        else:
            axes = [axis for axis, size in enumerate(masks.shape) if size == count]
            if len(axes) != 1:
                raise ValueError(f"{path}: cannot match mask shape {masks.shape} to {count} frames")
            values = np.moveaxis(masks, axes[0], 0).reshape(count, -1).any(axis=1)
        return binary_labels(values, count, path)

    return ordered_files(train_dir, VIDEO_EXTENSIONS), ordered_files(test_dir, VIDEO_EXTENSIONS), labels


def shanghaitech_layout(source, labels_path):
    root = child_directory(path for path in (source, source / "shanghaitech") if (path / "testing").is_dir())
    train_dir = child_directory((root / "training" / "frames", root / "training" / "videos"))
    test_dir = child_directory((root / "testing" / "frames", root / "testing" / "test_frames"))
    labels_dir = child_directory((labels_path or root / "testing" / "test_frame_mask",))

    def labels(clip, count):
        path = labels_dir / f"{clip.name}.npy"
        return binary_labels(np.load(path, allow_pickle=False), count, path)

    train = image_clips(train_dir) + ordered_files(train_dir, VIDEO_EXTENSIONS)
    return train, image_clips(test_dir), labels


def prepare(dataset, source, output, labels_path=None, resize=None):
    loaders = {"ped2": ped2_layout, "avenue": avenue_layout, "shanghaitech": shanghaitech_layout}
    if output.exists():
        raise FileExistsError(f"{output} already exists. Choose a new output directory.")
    if resize is not None and any(dimension < 1 for dimension in resize):
        raise ValueError("Resize dimensions must be positive")
    train, test, get_labels = loaders[dataset](source, labels_path)
    if not train or not test:
        raise ValueError(f"{source}: expected nonempty train and test splits")
    output.parent.mkdir(parents=True, exist_ok=True)
    anomaly_frames = 0
    totals = {}
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        work = Path(temporary) / "dataset"
        (work / "labels").mkdir(parents=True)
        for split, clips in (("train", train), ("test", test)):
            split_dir = work / split
            split_dir.mkdir()
            totals[split] = 0
            for clip in clips:
                clip_name = clip.name if clip.is_dir() else clip.stem
                count = write_clip(clip, split_dir / clip_name, resize)
                totals[split] += count
                if split == "test":
                    labels = get_labels(clip, count)
                    np.save(work / "labels" / f"{clip_name}.npy", labels, allow_pickle=False)
                    anomaly_frames += int(labels.sum())
            print(f"{split}: {len(clips)} clips, {totals[split]} frames", flush=True)
        if resize is not None:
            metadata = {
                "dataset": dataset,
                "train": {"videos": len(train), "frames": totals["train"]},
                "test": {"videos": len(test), "frames": totals["test"], "anomalous_frames": anomaly_frames},
                "frames": {
                    "first_output_index": 0,
                    "format": "JPEG",
                    "resize_width_height": list(resize),
                    "interpolation": "bilinear",
                    "ffmpeg_qscale": 2,
                    "pillow_quality": 95,
                },
            }
            (work / "dataset.json").write_text(json.dumps(metadata, indent=2) + "\n")
        work.rename(output)
    print(f"Prepared {output} with {anomaly_frames} anomalous test frames.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("ped2", "avenue", "shanghaitech"))
    parser.add_argument("--source", type=Path, required=True, help="Extracted benchmark dataset")
    parser.add_argument("--output", type=Path, required=True, help="New directory for train/, test/, and labels/")
    parser.add_argument("--labels", type=Path, help="Separate extracted labels directory or Ped2 .m file")
    parser.add_argument("--resize", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"), help="Resize during extraction")
    args = parser.parse_args()
    prepare(args.dataset, args.source, args.output, args.labels, args.resize)


if __name__ == "__main__":
    main()
