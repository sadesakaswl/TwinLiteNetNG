from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor
from torchvision.io import ImageReadMode, decode_image


PHOTO_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".gif"}
PADDING = 114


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
