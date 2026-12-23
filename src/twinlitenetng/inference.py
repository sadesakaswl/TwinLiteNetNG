from glob import glob
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torchvision.io import write_jpeg, write_png
from tqdm import tqdm

from .data import PHOTO_SUFFIXES, letterbox, read_photo, resize_image
from .engine import as_heads, prepare_input
from .settings import TaskSelection, selected_tasks


class CompiledInference(nn.Module):
    """Compile only the model forward, after loading weights and converting dtype."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    @torch.compile(mode="max-autotune", fullgraph=True, dynamic=True)
    def forward(self, x: Tensor) -> Tensor | tuple[Tensor, Tensor]:
        return self.model(x)


def photo_paths(source: str) -> list[Path]:
    path = Path(source).expanduser()
    if path.is_file():
        candidates = [path]
    elif path.is_dir():
        candidates = list(path.iterdir())
    else:
        candidates = [Path(match) for match in glob(str(path))]
    photos = sorted(p for p in candidates if p.is_file() and p.suffix.lower() in PHOTO_SUFFIXES)
    if not photos:
        raise ValueError(f"No supported photos found at {source!r}; video and webcam inputs are not supported")
    return photos


@torch.inference_mode()
def overlay(model: nn.Module, image: Tensor, size: int, task: TaskSelection) -> Tensor:
    padded, (rows, cols) = letterbox(image, size)
    predictions = as_heads(model(prepare_input(padded.unsqueeze(0), model)))
    colored = image.clone()
    for head, prediction in zip(selected_tasks(task), predictions, strict=True):
        logits = prediction[:, :, rows, cols].float()
        mask = F.interpolate(logits, size=image.shape[-2:], mode="bilinear", align_corners=False)
        foreground = mask.argmax(dim=1)[0].cpu().bool()
        color = image.new_tensor([0, 255, 0] if head == "DA" else [255, 0, 0])
        colored[:, foreground] = ((image[:, foreground].short() + color[:, None]) // 2).byte()
    return colored


def infer(model: nn.Module, source: str, save_dir: Path, size: int, task: TaskSelection) -> None:
    photos = photo_paths(source)
    jpeg_suffixes = {".jpg", ".jpeg"}
    sources = {path.resolve() for path in photos}
    source_ids = {(stat.st_dev, stat.st_ino) for stat in map(Path.stat, photos)}
    targets: dict[Path, Path] = {}
    used: set[Path] = set()
    for path in photos:
        name = path.name if path.suffix.lower() in jpeg_suffixes | {".png"} else f"{path.name}.png"
        target = save_dir / name
        resolved = target.resolve()
        if resolved in sources:
            raise ValueError(f"Output would overwrite a source photo: {target}")
        if target.exists():
            stat = target.stat()
            if (stat.st_dev, stat.st_ino) in source_ids:
                raise ValueError(f"Output would overwrite a source photo: {target}")
        if resolved in used:
            raise ValueError(f"Multiple photos would use the same output path: {target}")
        used.add(resolved)
        targets[path] = target

    save_dir.mkdir(parents=True, exist_ok=True)
    for path, target in tqdm(targets.items(), desc="Segmenting photos"):
        result = resize_image(overlay(model, read_photo(path), size, task), (720, 1280))
        with NamedTemporaryFile(dir=save_dir, delete=False) as file:
            temporary = Path(file.name)
        try:
            if path.suffix.lower() in jpeg_suffixes:
                write_jpeg(result, str(temporary), quality=95)
            else:
                write_png(result, str(temporary))
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
    print(f"Saved {len(photos)} annotated photo(s) to {save_dir}")
