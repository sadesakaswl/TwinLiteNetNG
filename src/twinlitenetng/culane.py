from pathlib import Path

import torch
from torch import Tensor
from torch.utils.data import Dataset

from .data import RawSample, Sample, prepare_sample
from .images import read_photo
from .settings import Hyperparameters, TaskSelection

LANE_WIDTH = 16  # Native-image pixels, following CULane's w16 segmentation labels.


def _lane_mask(path: Path, size: tuple[int, int]) -> Tensor:
    height, width = size
    mask = torch.zeros((1, height, width), dtype=torch.uint8)
    starts, ends = [], []
    with path.open() as annotation:
        for number, line in enumerate(annotation, start=1):
            coords = line.split()
            if not coords:
                continue
            try:
                points = [round(float(value)) for value in coords]
                if len(points) < 4 or len(points) % 2:
                    raise ValueError("a lane needs at least two x/y pairs")
            except (ValueError, OverflowError) as error:
                raise ValueError(f"Invalid CULane annotation {path}:{number}: {error}") from error
            lane = list(zip(points[::2], points[1::2], strict=True))
            starts.extend(lane[:-1])
            ends.extend(lane[1:])
    if not starts:
        return mask

    # Rasterize each stroke by testing pixels in its clipped bounding box
    # against the distance to the finite segment. Unioning yields round joins.
    a = torch.tensor(starts, dtype=torch.float32)
    b = torch.tensor(ends, dtype=torch.float32)
    radius = LANE_WIDTH / 2
    lo = (torch.minimum(a, b) - radius).ceil().long().clamp_min(0)
    hi = (torch.maximum(a, b) + radius).floor().long().minimum(torch.tensor([width - 1, height - 1]))
    spans = (hi - lo + 1).clamp_min(0)
    area = spans.prod(dim=1)
    segment = torch.repeat_interleave(area)
    offset = torch.arange(segment.numel()) - (area.cumsum(0) - area)[segment]
    stride = spans[segment, 0]
    x, y = lo[segment].T
    x = x + offset % stride
    y = y + offset // stride
    direction = b - a
    delta = torch.stack((x, y), dim=1) - a[segment]
    direction_per_pixel = direction[segment]
    length2 = direction.square().sum(dim=1).clamp_min(1)
    t = ((delta * direction_per_pixel).sum(dim=1) / length2[segment]).clamp_(0, 1)
    inside = (delta - t[:, None] * direction_per_pixel).square().sum(dim=1) <= radius**2
    mask[0, y[inside], x[inside]] = 255
    return mask


class RawCULane(Dataset[RawSample]):
    """Decode photos and rasterize binary lane masks from matching .lines.txt files."""

    def __init__(self, root: Path, split: str, task: TaskSelection, hyp: Hyperparameters) -> None:
        if task == "DA":
            raise ValueError("CULane only supplies lane-line (LL) annotations")
        listing = root / "list" / f"{split}.txt"
        try:
            entries = listing.read_text().splitlines()
        except FileNotFoundError as error:
            raise FileNotFoundError(f"CULane {split} split is required for lane-line tasks: {listing}") from error
        self.paths = [root / line.strip().lstrip("/") for line in entries if line.strip()]
        if not self.paths:
            raise ValueError(f"No photos listed in {listing}")
        self.task = task
        self.hyp = hyp
        self.training = split == "train"

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> RawSample:
        path = self.paths[index]
        image = read_photo(path)
        lane = _lane_mask(path.with_suffix(".lines.txt"), image.shape[-2:])
        return str(path), image, (None, lane) if self.task == "both" else (lane,)


class CULane(RawCULane):
    def __getitem__(self, index: int) -> Sample:
        path, image, masks = super().__getitem__(index)
        image, targets = prepare_sample(image, masks, self.hyp, self.training)
        return path, image, targets
