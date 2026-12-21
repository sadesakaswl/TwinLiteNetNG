from pathlib import Path

import torch
from torch.utils.data import Dataset
from torchvision.io import ImageReadMode, decode_image

from .data import RawSample, Sample, prepare_sample
from .images import PHOTO_SUFFIXES, read_photo
from .settings import Hyperparameters, TaskSelection, selected_tasks

LABEL_DIRS = {"DA": "drivable_area_annotations", "LL": "lane_line_annotations"}


class RawBDD100K(Dataset[RawSample]):
    """Decode photos and selected masks on CPU at their native sizes."""

    def __init__(self, root: Path, split: str, task: TaskSelection, hyp: Hyperparameters) -> None:
        directory = root / "images" / split
        self.paths = sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in PHOTO_SUFFIXES)
        if not self.paths:
            raise ValueError(f"No photos found in {directory}")
        self.label_dirs = tuple(root / LABEL_DIRS[head] / split for head in selected_tasks(task))
        self.hyp = hyp
        self.training = split == "train"

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> RawSample:
        path = self.paths[index]
        image = read_photo(path)
        masks = []
        for directory in self.label_dirs:
            label_path = directory / path.with_suffix(".png").name
            if not label_path.is_file():
                raise FileNotFoundError(f"Missing annotation: {label_path}")
            mask = decode_image(str(label_path), mode=ImageReadMode.GRAY)
            if mask.dtype == torch.uint16:
                mask = (mask.to(torch.int32) >> 8).to(torch.uint8)
            masks.append(mask)
        return str(path), image, tuple(masks)


class BDD100K(RawBDD100K):
    def __getitem__(self, index: int) -> Sample:
        path, image, masks = super().__getitem__(index)
        image, targets = prepare_sample(image, masks, self.hyp, self.training)
        return path, image, targets
