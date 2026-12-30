import csv
import json
import math
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch import Tensor
from torch.utils.data import Dataset
from torchvision.io import ImageReadMode, decode_image
from torchvision.transforms.v2 import functional as TF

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


def _cuda_params(image: Tensor, *values: float | tuple[float, ...]) -> Tensor:
    # Stage sampled values on pinned host memory for a nonblocking upload.
    return torch.tensor(values, dtype=torch.float32, device="cpu", pin_memory=True).to(
        image.device, non_blocking=True,
    )


def _sample_warp(image: Tensor, masks: Tensor, grid: Tensor) -> tuple[Tensor, Tensor]:
    data = torch.cat((image.float() - PADDING, masks.float()), dim=1)
    warped = F.grid_sample(data, grid, mode="bilinear", align_corners=False)
    photo = (warped[:, :3] + PADDING).round().clamp_(0, 255).to(torch.uint8)
    labels = warped[:, 3:].round().clamp_(0, 255).to(masks.dtype)
    return photo, labels


# Per-sample augmentation kernels accept varying image sizes.
@torch.compile(mode="max-autotune", fullgraph=True, dynamic=True)
def _warp_cuda(image: Tensor, masks: Tensor, params: Tensor) -> tuple[Tensor, Tensor]:
    photo, labels = _warp_batch(image[None], masks[None], params[None])
    return photo[0], labels[0]


def _warp_batch(image: Tensor, masks: Tensor, params: Tensor) -> tuple[Tensor, Tensor]:
    h, w = image.shape[-2:]
    xx, xy, yx, yy, tx, ty = params[:, :, None, None].unbind(1)
    y, x = torch.meshgrid(torch.arange(h, device=image.device), torch.arange(w, device=image.device), indexing="ij")
    dx, dy = x - tx, y - ty
    gx = (dx * xx - dy * xy + (w / 2 + 0.5)) / w * 2 - 1
    gy = (dy * yy - dx * yx + (h / 2 + 0.5)) / h * 2 - 1
    return _sample_warp(image, masks, torch.stack((gx, gy), dim=-1))


def _draw_warp(h: int, w: int, hyp: Hyperparameters) -> tuple[float, ...]:
    angle = math.radians(random.uniform(-hyp.degrees, hyp.degrees))
    scale = random.uniform(1 - hyp.scale, 1.5 + hyp.scale)
    cos, sin = scale * math.cos(angle), scale * math.sin(angle)
    sx, sy = [math.tan(math.radians(random.uniform(-hyp.shear, hyp.shear))) for _ in range(2)]
    tx = random.uniform(0.5 - hyp.translate, 0.5 + hyp.translate) * w
    ty = random.uniform(0.5 - hyp.translate, 0.5 + hyp.translate) * h
    return cos, sin, sx, sy, tx, ty


def _inverse_warp(cos: float, sin: float, sx: float, sy: float, tx: float, ty: float) -> tuple[float, ...]:
    # Invert shear @ rotation on the host using the sampled scalars.
    a, b = cos - sx * sin, sin + sx * cos
    c, d = sy * cos - sin, sy * sin + cos
    inv_det = 1 / (a * d - b * c)
    return d * inv_det, b * inv_det, c * inv_det, a * inv_det, tx, ty


def random_warp(image: Tensor, masks: Tensor, hyp: Hyperparameters) -> tuple[Tensor, Tensor]:
    """Apply one sampled affine transform to the photo and every mask."""
    h, w = image.shape[-2:]
    warp = _draw_warp(h, w, hyp)
    if image.is_cuda:
        params = _cuda_params(image, *_inverse_warp(*warp))
        # Keep outputs outside graph storage so the next transform cannot overwrite them.
        image, masks = _warp_cuda(image, masks, params)
        return image.clone(), masks.clone()
    y, x = torch.meshgrid(torch.arange(h, device=image.device), torch.arange(w, device=image.device), indexing="ij")
    cos, sin, sx, sy, tx, ty = warp
    rotation = torch.tensor([[cos, sin], [-sin, cos]])
    shear = torch.tensor([[1.0, sx], [sy, 1.0]])
    inverse = torch.linalg.inv(shear @ rotation)
    coords = torch.stack((x - tx, y - ty), dim=-1) @ inverse.T
    grid = (coords + torch.tensor([w / 2 + 0.5, h / 2 + 0.5])) / torch.tensor([w, h]) * 2 - 1
    photo, labels = _sample_warp(image[None], masks[None], grid[None])
    return photo[0], labels[0]


def _draw_gains(hyp: Hyperparameters) -> list[float]:
    return [1 + random.uniform(-gain, gain) for gain in (hyp.hgain, hyp.sgain, hyp.vgain)]


def augment_hsv(image: Tensor, hyp: Hyperparameters) -> Tensor:
    """Multiply hue, saturation and value independently, as in the original augmentation."""
    gains = _draw_gains(hyp)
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
    # Subtract before scaling: fused CUDA arithmetic can otherwise wrap equal G/B to hue 6.
    r, g, b = (image.float() if image.is_cuda else rgb).unbind()
    hue = torch.where(primary == 0, g - b, torch.where(primary == 1, b - r, r - g))
    if image.is_cuda:
        hue = hue / 255
    hue = ((hue / chroma.clamp_min(1e-8) + 2 * primary) % 6 * gains[0]) % 6
    saturation = (chroma / value.clamp_min(1e-8) * gains[1]).clamp(0, 1)
    value = (value * gains[2]).clamp(0, 1)
    offsets = hue + (5 - 2 * torch.arange(3, device=rgb.device, dtype=rgb.dtype)).view(3, *([1] * hue.ndim))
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
    bilateral, gaussian, (top, left, ch, cw) = _draw_tail(*image.shape[-2:], hyp)
    image = _blur(image, bilateral, gaussian)
    return image[:, top:top + ch, left:left + cw], masks[:, top:top + ch, left:left + cw]


def _draw_tail(
    h: int, w: int, hyp: Hyperparameters,
) -> tuple[float | None, float | None, tuple[int, int, int, int]]:
    bilateral = random.uniform(0.05, 1) if random.random() < hyp.prob_bilateral else None
    gaussian = random.uniform(0.15, 1.3) if random.random() < hyp.prob_gaussian else None
    ch, cw = hyp.height_crop, hyp.width_crop
    crop = (0, 0, h, w)
    if random.random() < hyp.prob_crop and ch <= h and cw <= w:
        crop = (random.randint(0, h - ch), random.randint(0, w - cw), ch, cw)
    return bilateral, gaussian, crop


def _blur(image: Tensor, bilateral: float | None, gaussian: float | None) -> Tensor:
    if bilateral is not None:
        sigma = bilateral
        if image.is_cuda:
            params = _cuda_params(image, 2 * sigma**2, max(1, math.ceil(2 * sigma)))
            image = _bilateral_cuda(image, params).clone()
        else:
            image = bilateral_blur(image, sigma)
    if gaussian is not None:
        sigma = gaussian
        radius = min(math.ceil(3 * sigma), min(image.shape[-2:]) - 1)
        if radius:
            if image.is_cuda:
                image = _gaussian_cuda(image, _cuda_params(image, sigma, radius)).clone()
            else:
                image = TF.gaussian_blur(image, [2 * radius + 1] * 2, [sigma, sigma])
    return image


def prepare_sample(
    image: Tensor, masks: tuple[Tensor, ...], hyp: Hyperparameters, training: bool,
) -> tuple[Tensor, tuple[Tensor, ...]]:
    if training:
        aligned = torch.cat([resize_image(mask, image.shape[-2:]) for mask in masks])
        image, aligned = augment(image, aligned, hyp)
        masks = aligned.split(1)
    image = resize_image(image, LABEL_SIZE)
    labels = torch.cat([resize_image(mask, LABEL_SIZE) for mask in masks]) > 1
    # The loss and metrics exclude the padding.
    image = F.pad(image, (0, 0, PAD_ROWS, PAD_ROWS), value=PADDING)
    targets = torch.stack((~labels, labels), dim=1).float().unbind()
    return image, targets


def collate_raw(batch: list[RawSample]) -> list[RawSample]:
    """Keep ragged samples in standard containers for DataLoader pinning."""
    return batch


def _resize_batch(images: Tensor, size: tuple[int, int]) -> Tensor:
    if images.shape[-2:] == size:
        return images
    return F.interpolate(images.float(), size, mode="bilinear", align_corners=False).round().byte()


@torch.compile(fullgraph=True)
def _augment_batch(images: Tensor, masks: tuple[Tensor, ...], params: Tensor) -> tuple[Tensor, Tensor]:
    aligned = torch.cat([_resize_batch(mask, images.shape[-2:]) for mask in masks], dim=1)
    warped, labels = _warp_batch(images, aligned, params[:, :6])
    warp, hsv, flip = params[:, 6:9, None, None, None].bool().unbind(1)
    images = torch.where(warp, warped, images)
    aligned = torch.where(warp, labels, aligned)
    gains = params[:, 9:12].T[:, :, None, None]
    adjusted = _adjust_hsv(images.transpose(0, 1), gains).transpose(0, 1)
    images = torch.where(hsv, adjusted, images)
    return torch.where(flip, images.flip(-1), images), torch.where(flip, aligned.flip(-1), aligned)


def _crop_resize(data: Tensor, crops: Tensor) -> Tensor:
    # Bilinear half-pixel coordinates, clamped to each crop rather than the whole photo.
    top, left, height, width = crops[:, :, None, None].unbind(1)
    h, w = LABEL_SIZE
    y = (torch.arange(h, device=data.device)[:, None] + 0.5) * (height / h) - 0.5
    x = (torch.arange(w, device=data.device) + 0.5) * (width / w) - 0.5
    y, x = y.clamp_min(0), x.clamp_min(0)
    dy, dx = (y - y.floor())[..., None], (x - x.floor())[..., None]
    y0, x0 = (top + y.floor()).long(), (left + x.floor()).long()
    y1 = torch.minimum(y0 + 1, (top + height - 1).long())
    x1 = torch.minimum(x0 + 1, (left + width - 1).long())
    n = torch.arange(data.shape[0], device=data.device)[:, None, None]
    upper = torch.lerp(data[n, :, y0, x0].float(), data[n, :, y0, x1].float(), dx)
    lower = torch.lerp(data[n, :, y1, x0].float(), data[n, :, y1, x1].float(), dx)
    return torch.lerp(upper, lower, dy).round().byte().permute(0, 3, 1, 2)


def _finish_batch(images: Tensor, masks: Tensor) -> tuple[Tensor, tuple[Tensor, ...]]:
    images = F.pad(images, (0, 0, PAD_ROWS, PAD_ROWS), value=PADDING)
    labels = masks > 1
    targets = tuple(torch.stack((~head, head), dim=1).float().contiguous() for head in labels.unbind(1))
    return images.contiguous(), targets


@torch.compile(fullgraph=True)
def _finish_train(images: Tensor, masks: Tensor, crops: Tensor) -> tuple[Tensor, tuple[Tensor, ...]]:
    resized = _crop_resize(torch.cat((images, masks), dim=1), crops)
    return _finish_batch(resized[:, :3], resized[:, 3:])


@torch.compile(fullgraph=True)
def _finish_val(images: Tensor, masks: tuple[Tensor, ...]) -> tuple[Tensor, tuple[Tensor, ...]]:
    labels = torch.cat([_resize_batch(mask, LABEL_SIZE) for mask in masks], dim=1)
    return _finish_batch(_resize_batch(images, LABEL_SIZE), labels)


def _uniform_batch(
    batch: list[RawSample], device: torch.device, hyp: Hyperparameters, training: bool, full_batch: int | None,
) -> tuple[tuple[str, ...], Tensor, tuple[Tensor, ...]]:
    paths, photos, heads = zip(*batch, strict=True)
    # Pad the tail without consuming any extra random draws.
    padding = (full_batch or len(batch)) - len(batch)

    def upload(items: tuple[Tensor, ...]) -> Tensor:
        tensors = [item.to(device, non_blocking=True) for item in items]
        return torch.stack(tensors + [tensors[-1]] * padding)

    images = upload(photos)
    masks = tuple(upload(head) for head in zip(*heads, strict=True))
    if training:
        h, w = images.shape[-2:]
        rows, blurs = [], []
        for i in range(len(batch)):
            warp = random.random() < hyp.prob_perspective
            affine = _inverse_warp(*_draw_warp(h, w, hyp)) if warp else (0,) * 6
            hsv = random.random() < hyp.prob_hsv
            gains = _draw_gains(hyp) if hsv else (1, 1, 1)
            flip = random.random() < hyp.prob_flip
            bilateral, gaussian, crop = _draw_tail(h, w, hyp)
            if bilateral or gaussian:
                blurs.append((i, bilateral, gaussian))
            rows.append((*affine, warp, hsv, flip, *gains, *crop))
        params = _cuda_params(images, *(rows + [rows[-1]] * padding))
        images, aligned = _augment_batch(images, masks, params)
        for i, bilateral, gaussian in blurs:
            images[i].copy_(_blur(images[i].contiguous(), bilateral, gaussian))
        images, targets = _finish_train(images, aligned, params[:, 12:])
    else:
        images, targets = _finish_val(images, masks)
    return paths, images[:len(batch)], tuple(head[:len(batch)] for head in targets)


def prepare_cuda_batch(
    batch: list[RawSample], device: torch.device | str, hyp: Hyperparameters, training: bool,
    *, full_batch: int | None = None,
) -> tuple[tuple[str, ...], Tensor, tuple[Tensor, ...]]:
    """Pass the loader's full_batch size to reuse compiled graphs for the short tail."""
    device = torch.device(device)
    paths, images, targets = [], [], []
    with torch.autocast(device.type, enabled=False):
        if device.type == "cuda" and len({
            (image.shape, *(mask.shape for mask in masks)) for _, image, masks in batch
        }) == 1:
            return _uniform_batch(batch, device, hyp, training, full_batch)
        for path, image, masks in batch:
            image, heads = prepare_sample(
                image.to(device, non_blocking=True),
                tuple(mask.to(device, non_blocking=True) for mask in masks),
                hyp, training,
            )
            paths.append(path)
            images.append(image)
            targets.append(heads)
    return tuple(paths), torch.stack(images), tuple(torch.stack(head) for head in zip(*targets, strict=True))


LABEL_DIRS = {"DA": "drivable_area_annotations", "LL": "lane_line_annotations"}


def _read_mask(path: Path) -> Tensor:
    mask = decode_image(str(path), mode=ImageReadMode.GRAY)
    return (mask.to(torch.int32) >> 8).to(torch.uint8) if mask.dtype == torch.uint16 else mask


class IDDRoad(Dataset):
    """IDD training polygons, with no lane supervision."""

    def __init__(self, root: Path, hyp: Hyperparameters) -> None:
        self.hyp = hyp
        self.samples = []
        for path in sorted((root / "leftImg8bit/train").glob("*/*_leftImg8bit.*")):
            name = path.stem.removesuffix("_leftImg8bit") + "_gtFine_polygons.json"
            annotation = root / "gtFine/train" / path.parent.name / name
            if not annotation.is_file():
                raise FileNotFoundError(f"Missing annotation: {annotation}")
            self.samples.append((path, annotation))
        if not self.samples:
            raise ValueError(f"No IDD training images in {root}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        path, annotation = self.samples[index]
        photo = read_photo(path)
        data = json.loads(annotation.read_bytes())
        h, w = photo.shape[-2:]
        if (w, h) != (data["imgWidth"], data["imgHeight"]):
            raise ValueError(f"IDD image and polygon dimensions differ: {path}")
        mask = Image.new("L", (w, h), 2)
        draw = ImageDraw.Draw(mask)
        ignored = {"drivable fallback", "unlabeled", "out of roi", "rectification border", "ego vehicle"}
        for obj in data["objects"]:
            if obj.get("deleted") or len(obj["polygon"]) < 3:
                continue
            label = obj["label"]
            value = 2 if label in ignored else int(label == "road")
            draw.polygon([tuple(point) for point in obj["polygon"]], fill=value)
        ids = TF.pil_to_tensor(mask)
        masks = tuple((ids == i).byte() * 255 for i in (1, 2))
        image, (road, ignore) = prepare_sample(photo, masks, self.hyp, True)
        return image, road * ignore[0]


class LaneNegatives(Dataset):
    """One reviewed, paint-free rectangle per row, in original image pixels."""

    def __init__(self, manifest: Path) -> None:
        self.rows = []
        with manifest.open(newline="", encoding="utf-8") as file:
            reader = csv.reader(file)
            if next(reader, None) != ["image", "x1", "y1", "x2", "y2"]:
                raise ValueError("LL negatives CSV must start with image,x1,y1,x2,y2")
            for name, *coords in reader:
                x1, y1, x2, y2 = map(int, coords)
                self.rows.append((manifest.parent / name, x1, y1, x2, y2))
        if not self.rows:
            raise ValueError("LL negatives CSV has no reviewed boxes")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        path, x1, y1, x2, y2 = self.rows[index]
        image = read_photo(path)
        h, w = image.shape[-2:]
        if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
            raise ValueError(f"Invalid LL negative box for {path}")
        # Round inward so neighboring pixels outside the reviewed box stay ignored.
        height, width = LABEL_SIZE
        left, right = math.ceil(x1 * width / w), x2 * width // w
        top, bottom = math.ceil(y1 * height / h), y2 * height // h
        if left >= right or top >= bottom:
            raise ValueError(f"LL negative box too small after resizing: {path}")
        mask = torch.zeros(LABEL_SIZE, dtype=torch.bool)
        mask[top:bottom, left:right] = True
        image = F.pad(resize_image(image, LABEL_SIZE), (0, 0, PAD_ROWS, PAD_ROWS), value=PADDING)
        return image, mask


class RawBDD100K(Dataset[RawSample]):
    """Decode photos and selected task masks on CPU."""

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
        label_name = path.with_suffix(".png").name
        for directory in self.label_dirs:
            label_path = directory / label_name
            if not label_path.is_file():
                raise FileNotFoundError(f"Missing annotation: {label_path}")
            masks.append(_read_mask(label_path))
        return str(path), image, tuple(masks)


class BDD100K(RawBDD100K):
    def __getitem__(self, index: int) -> Sample:
        path, image, masks = super().__getitem__(index)
        image, targets = prepare_sample(image, masks, self.hyp, self.training)
        return path, image, targets
