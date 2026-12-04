import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
IMAGE_SIZE = (224, 224)
FRAME_NUMBER = re.compile(r"(\d+)$")


def frame_paths(video_dir):
    video_dir = Path(video_dir)
    indexed = []
    for path in video_dir.iterdir():
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            number = FRAME_NUMBER.search(path.stem)
            if number is None:
                raise ValueError(f"Frame name must end in a number: {path}")
            indexed.append((int(number[0]), path))
    indexed.sort()
    if not indexed:
        raise ValueError(f"No image frames found in {video_dir}")
    if any(right != left + 1 for (left, _), (right, _) in zip(indexed, indexed[1:])):
        raise ValueError(f"Duplicate or missing frame numbers in {video_dir}")
    return tuple(path for _, path in indexed)


def read_frames(paths):
    frames = []
    for path in paths:
        with Image.open(path) as image:
            frame = image.convert("RGB").resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
            frames.append(np.asarray(frame, dtype=np.uint8))
    return torch.from_numpy(np.stack(frames)).permute(3, 0, 1, 2).float().div_(255)


class TrainingClips(Dataset):
    def __init__(self, root, frame_count, stride=1):
        if frame_count < 1 or stride < 1:
            raise ValueError("frame_count and stride must be positive")
        self.videos = []
        self.samples = []
        for video_dir in sorted(Path(root).iterdir()):
            if not video_dir.is_dir():
                continue
            paths = frame_paths(video_dir)
            for start in range(0, len(paths) - frame_count + 1, stride):
                self.samples.append((len(self.videos), start))
            self.videos.append(paths)
        if not self.samples:
            raise ValueError(f"No complete {frame_count}-frame training clips in {root}")
        self.frame_count = frame_count

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        video, start = self.samples[index]
        return read_frames(self.videos[video][start:start + self.frame_count])
