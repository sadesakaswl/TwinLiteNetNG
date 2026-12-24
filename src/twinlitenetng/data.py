import math
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import Dataset
from torchvision.io import ImageReadMode, decode_image
from torchvision.transforms.v2 import functional as TF

from .road_surface import augment_road_surface, road_surface_enabled
from .road_visibility import augment_road_visibility
from .settings import Hyperparameters, TaskSelection, selected_tasks

PHOTO_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".gif"}
PADDING = 114
LABEL_SIZE = (360, 640)
PAD_ROWS = 12
type RawSample = tuple[str, Tensor, tuple[Tensor, ...]]
type Sample = tuple[str, Tensor, tuple[Tensor, ...]]


def read_photo(path: Path) -> Tensor:
    """Decode an RGB photo into a CHW uint8 tensor (first frame for GIFs)."""
    image = decode_image(str(path), mode=ImageReadMode.RGB)
    if image.ndim == 4:
        image = image[0]
    if image.dtype == torch.uint16:
        image = (image.to(torch.int32) >> 8).to(torch.uint8)
    return image.contiguous()


def resize_image(image: Tensor, size: tuple[int, int]) -> Tensor:
    if image.shape[-2:] == size:
        return image
    resized = F.interpolate(image[None].float(), size, mode="bilinear", align_corners=False)
    return resized[0].round().clamp_(0, 255).to(image.dtype)


def letterbox(image: Tensor, size: int) -> tuple[Tensor, tuple[slice, slice]]:
    """Fit in a square and pad to model stride; return the unpadded region."""
    height, width = image.shape[-2:]
    ratio = size / max(height, width)
    h, w = max(1, round(height * ratio)), max(1, round(width * ratio))
    dh, dw = -h % 32, -w % 32
    top, left = dh // 2, dw // 2
    padded = F.pad(resize_image(image, (h, w)), (left, dw - left, top, dh - top), value=PADDING)
    return padded, (slice(top, top + h), slice(left, left + w))


def _cuda_params(image: Tensor, *values: float) -> Tensor:
    # Stage sampled values on pinned host memory for a nonblocking upload.
    return torch.tensor(values, dtype=torch.float32, device="cpu", pin_memory=True).to(
        image.device, non_blocking=True,
    )


def _sample_warp(image: Tensor, masks: Tensor, grid: Tensor) -> tuple[Tensor, Tensor]:
    data = torch.cat((image.float() - PADDING, masks.float()))
    warped = F.grid_sample(data[None], grid[None], mode="bilinear", align_corners=False)[0]
    photo = (warped[:3] + PADDING).round().clamp_(0, 255).to(torch.uint8)
    labels = warped[3:].round().clamp_(0, 255).to(masks.dtype)
    return photo, labels


# Per-sample augmentation kernels accept varying image sizes.
@torch.compile(mode="max-autotune", fullgraph=True, dynamic=True)
def _warp_cuda(image: Tensor, masks: Tensor, params: Tensor) -> tuple[Tensor, Tensor]:
    h, w = image.shape[-2:]
    xx, xy, yx, yy, tx, ty = params.unbind()
    y, x = torch.meshgrid(torch.arange(h, device=image.device), torch.arange(w, device=image.device), indexing="ij")
    dx, dy = x - tx, y - ty
    gx = (dx * xx - dy * xy + (w / 2 + 0.5)) / w * 2 - 1
    gy = (dy * yy - dx * yx + (h / 2 + 0.5)) / h * 2 - 1
    return _sample_warp(image, masks, torch.stack((gx, gy), dim=-1))


def random_warp(image: Tensor, masks: Tensor, hyp: Hyperparameters) -> tuple[Tensor, Tensor]:
    """Apply one sampled affine transform to the photo and every mask."""
    h, w = image.shape[-2:]
    angle = math.radians(random.uniform(-hyp.degrees, hyp.degrees))
    scale = random.uniform(1 - hyp.scale, 1.5 + hyp.scale)
    cos, sin = scale * math.cos(angle), scale * math.sin(angle)
    sx, sy = [math.tan(math.radians(random.uniform(-hyp.shear, hyp.shear))) for _ in range(2)]
    tx = random.uniform(0.5 - hyp.translate, 0.5 + hyp.translate) * w
    ty = random.uniform(0.5 - hyp.translate, 0.5 + hyp.translate) * h
    if image.is_cuda:
        # Invert shear @ rotation on the host using the sampled scalars.
        a, b = cos - sx * sin, sin + sx * cos
        c, d = sy * cos - sin, sy * sin + cos
        inv_det = 1 / (a * d - b * c)
        params = _cuda_params(image, d * inv_det, b * inv_det, c * inv_det, a * inv_det, tx, ty)
        # Keep outputs outside graph storage so the next transform cannot overwrite them.
        image, masks = _warp_cuda(image, masks, params)
        return image.clone(), masks.clone()
    y, x = torch.meshgrid(torch.arange(h, device=image.device), torch.arange(w, device=image.device), indexing="ij")
    rotation = torch.tensor([[cos, sin], [-sin, cos]])
    shear = torch.tensor([[1.0, sx], [sy, 1.0]])
    inverse = torch.linalg.inv(shear @ rotation)
    coords = torch.stack((x - tx, y - ty), dim=-1) @ inverse.T
    grid = (coords + torch.tensor([w / 2 + 0.5, h / 2 + 0.5])) / torch.tensor([w, h]) * 2 - 1
    return _sample_warp(image, masks, grid)


def augment_hsv(image: Tensor, hyp: Hyperparameters) -> Tensor:
    """Multiply hue, saturation and value independently, as in the original augmentation."""
    gains = [1 + random.uniform(-gain, gain) for gain in (hyp.hgain, hyp.sgain, hyp.vgain)]
    if image.is_cuda:
        return _hsv_cuda(image, _cuda_params(image, *gains)).clone()
    return _adjust_hsv(image, gains)


@torch.compile(mode="max-autotune", fullgraph=True, dynamic=True)
def _hsv_cuda(image: Tensor, gains: Tensor) -> Tensor:
    return _adjust_hsv(image, gains)


def _adjust_hsv(image: Tensor, gains: list[float] | Tensor) -> Tensor:
    rgb = image.float() / 255
    value, primary = rgb.max(dim=0)
    chroma = value - rgb.amin(dim=0)
    r, g, b = rgb.unbind()
    hue = torch.where(primary == 0, g - b, torch.where(primary == 1, b - r, r - g))
    hue = ((hue / chroma.clamp_min(1e-8) + 2 * primary) % 6 * gains[0]) % 6
    saturation = (chroma / value.clamp_min(1e-8) * gains[1]).clamp(0, 1)
    value = (value * gains[2]).clamp(0, 1)
    offsets = hue + (5 - 2 * torch.arange(3, device=rgb.device, dtype=rgb.dtype))[:, None, None]
    weights = torch.minimum(offsets % 6, 4 - offsets % 6).clamp(0, 1)
    return (value * (1 - saturation * weights) * 255).round().to(torch.uint8)


def bilateral_blur(image: Tensor, sigma: float) -> Tensor:
    """Small edge-preserving blur, using spatial and RGB distances as weights."""
    radius = max(1, math.ceil(2 * sigma))
    return _bilateral(image, 2 * sigma**2, radius)


@torch.compile(mode="max-autotune", fullgraph=True, dynamic=True)
def _bilateral_cuda(image: Tensor, params: Tensor) -> Tensor:
    spatial_variance, active_radius = params.unbind()
    # The sampled sigma is at most 1, so a radius-two stencil covers all draws.
    return _bilateral(image, spatial_variance, 2, active_radius)


def _bilateral(
    image: Tensor, spatial_variance: float | Tensor, radius: int, active_radius: Tensor | None = None,
) -> Tensor:
    rgb = image.float() / 255
    color_variance = rgb.var(unbiased=False).clamp_min(1e-6)
    h, w = rgb.shape[-2:]
    padded = F.pad(rgb, (radius,) * 4, mode="replicate")
    blended = rgb.clone()
    total = torch.ones_like(rgb[:1])
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dx == dy == 0:
                continue
            y, x = radius + dy, radius + dx
            neighbor = padded[:, y:y + h, x:x + w]
            distance = (neighbor - rgb).square().sum(dim=0, keepdim=True)
            spatial = (dx * dx + dy * dy) / spatial_variance
            logits = -distance / (2 * color_variance) - spatial
            if active_radius is not None:
                logits = torch.where(active_radius >= max(abs(dx), abs(dy)), logits, -math.inf)
            weight = torch.exp(logits)
            blended.addcmul_(weight, neighbor)
            total += weight
    return (blended / total * 255).round().to(torch.uint8)


@torch.compile(mode="max-autotune", fullgraph=True, dynamic=True)
def _gaussian_cuda(image: Tensor, params: Tensor) -> Tensor:
    sigma, active_radius = params.unbind()
    # ceil(3 * sigma) is at most four; reflect padding also needs radius < H, W.
    h, w = image.shape[-2:]
    radius = min(4, h - 1, w - 1)
    dtype = image.dtype if image.is_floating_point() else torch.float32
    offsets = torch.arange(-radius, radius + 1, device=image.device, dtype=dtype)
    logits = -((offsets * (1 / math.sqrt(2.0))) / sigma).square()
    weights = torch.where(offsets.abs() <= active_radius, logits, -math.inf).softmax(dim=0)
    kernel = (weights[:, None] * weights).expand(image.shape[0], 1, -1, -1)
    padded = F.pad(image[None].to(dtype), (radius,) * 4, mode="reflect")
    blurred = F.conv2d(padded, kernel, groups=image.shape[0])[0]
    return blurred if image.is_floating_point() else blurred.round().to(image.dtype)


def augment(image: Tensor, masks: Tensor, hyp: Hyperparameters) -> tuple[Tensor, Tensor]:
    if random.random() < hyp.prob_perspective:
        image, masks = random_warp(image, masks, hyp)
    if random.random() < hyp.prob_hsv:
        image = augment_hsv(image, hyp)
    # Flip is a single op per tensor, and crop can stay a pair of views.
    if random.random() < hyp.prob_flip:
        image, masks = image.flip(-1), masks.flip(-1)
    if random.random() < hyp.prob_bilateral:
        sigma = random.uniform(0.05, 1)
        if image.is_cuda:
            params = _cuda_params(image, 2 * sigma**2, max(1, math.ceil(2 * sigma)))
            image = _bilateral_cuda(image, params).clone()
        else:
            image = bilateral_blur(image, sigma)
    if random.random() < hyp.prob_gaussian:
        sigma = random.uniform(0.15, 1.3)
        radius = min(math.ceil(3 * sigma), min(image.shape[-2:]) - 1)
        if radius:
            if image.is_cuda:
                image = _gaussian_cuda(image, _cuda_params(image, sigma, radius)).clone()
            else:
                image = TF.gaussian_blur(image, [2 * radius + 1] * 2, [sigma, sigma])
    if random.random() < hyp.prob_crop:
        h, w = image.shape[-2:]
        ch, cw = hyp.height_crop, hyp.width_crop
        if ch <= h and cw <= w:
            top, left = random.randint(0, h - ch), random.randint(0, w - cw)
            image = image[:, top:top + ch, left:left + cw]
            masks = masks[:, top:top + ch, left:left + cw]
    return image, masks


def prepare_sample(
    image: Tensor, masks: tuple[Tensor, ...], hyp: Hyperparameters, training: bool, *, task: TaskSelection,
) -> tuple[Tensor, tuple[Tensor, ...]]:
    if training:
        aligned = torch.cat([resize_image(mask, image.shape[-2:]) for mask in masks])
        image, aligned = augment(image, aligned, hyp)
        masks = aligned.split(1)
    image = resize_image(image, LABEL_SIZE)
    labels = torch.cat([resize_image(mask, LABEL_SIZE) for mask in masks]) > 1
    if training:
        extra = labels[1] if len(labels) > 1 else None
        drivable, lanes = (extra, labels[0]) if task == "LL" else (labels[0], extra)
        if drivable is not None:
            image = augment_road_surface(image, hyp, drivable=drivable, lanes=lanes)
        image = augment_road_visibility(image, hyp, drivable=drivable, lanes=lanes)
    # Discard the optional placement-only mask for single-task training.
    labels = labels[:len(selected_tasks(task))]
    # The loss and metrics exclude the padding.
    image = F.pad(image, (0, 0, PAD_ROWS, PAD_ROWS), value=PADDING)
    targets = torch.stack((~labels, labels), dim=1).float().unbind()
    return image, targets


def collate_raw(batch: list[RawSample]) -> list[RawSample]:
    """Keep ragged samples in standard containers for DataLoader pinning."""
    return batch


def prepare_cuda_batch(
    batch: list[RawSample], device: torch.device | str, hyp: Hyperparameters, training: bool, *, task: TaskSelection,
) -> tuple[tuple[str, ...], Tensor, tuple[Tensor, ...]]:
    """Transfer raw samples and preprocess on device in the main process."""
    device = torch.device(device)
    paths, images, targets = [], [], []
    with torch.autocast(device.type, enabled=False):
        for path, image, masks in batch:
            image, heads = prepare_sample(
                image.to(device, non_blocking=True),
                tuple(mask.to(device, non_blocking=True) for mask in masks),
                hyp, training, task=task,
            )
            paths.append(path)
            images.append(image)
            targets.append(heads)
    return tuple(paths), torch.stack(images), tuple(torch.stack(head) for head in zip(*targets, strict=True))


LABEL_DIRS = {"DA": "drivable_area_annotations", "LL": "lane_line_annotations"}


def _read_mask(path: Path) -> Tensor:
    mask = decode_image(str(path), mode=ImageReadMode.GRAY)
    return (mask.to(torch.int32) >> 8).to(torch.uint8) if mask.dtype == torch.uint16 else mask


class RawBDD100K(Dataset[RawSample]):
    """Decode photos and task masks on CPU, optionally adding a placement-only mask."""

    def __init__(self, root: Path, split: str, task: TaskSelection, hyp: Hyperparameters) -> None:
        directory = root / "images" / split
        self.paths = sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in PHOTO_SUFFIXES)
        if not self.paths:
            raise ValueError(f"No photos found in {directory}")
        self.label_dirs = tuple(root / LABEL_DIRS[head] / split for head in selected_tasks(task))
        self.task = task
        self.hyp = hyp
        self.training = split == "train"
        self.placement_dir = None
        visibility_needs_aux = hyp.prob_wet_road > 0 if task == "LL" else hyp.prob_faded_lane > 0
        if self.training and task != "both" and (visibility_needs_aux or road_surface_enabled(hyp)):
            directory = root / LABEL_DIRS["DA" if task == "LL" else "LL"] / split
            if directory.is_dir():
                self.placement_dir = directory

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> RawSample:
        path = self.paths[index]
        image = read_photo(path)
        masks = []
        label_name = path.with_suffix(".png").name
        for directory in self.label_dirs:
            label_path = directory / label_name
            if not label_path.is_file():
                raise FileNotFoundError(f"Missing annotation: {label_path}")
            masks.append(_read_mask(label_path))
        if self.placement_dir is not None:
            placement_path = self.placement_dir / label_name
            # Keep the mask count fixed when the auxiliary annotation is missing.
            masks.append(_read_mask(placement_path) if placement_path.is_file() else torch.zeros_like(masks[0]))
        return str(path), image, tuple(masks)


class BDD100K(RawBDD100K):
    def __getitem__(self, index: int) -> Sample:
        path, image, masks = super().__getitem__(index)
        image, targets = prepare_sample(image, masks, self.hyp, self.training, task=self.task)
        return path, image, targets
