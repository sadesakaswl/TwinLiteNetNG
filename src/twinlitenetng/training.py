"""Differentiable training region; keep checkpoint and optimizer ownership outside Dynamo."""

import torch
from torch import Tensor, nn

from .losses import SegmentationLoss


class CompiledMuon(torch.optim.Muon):
    """Compile the native update separately from GradScaler's overflow checks."""

    # The backward graph owns .grad storage. A second CUDA graph must not
    # start a new replay before both optimizers have consumed those gradients.
    @torch.compile(fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
    def step(self, closure=None):
        return super().step(closure)


class TrainingObjective(nn.Module):
    def __init__(self, model: nn.Module, criterion: SegmentationLoss) -> None:
        super().__init__()
        self.model = model
        self.criterion = criterion

    def forward(self, images: Tensor, targets: tuple[Tensor, ...]) -> tuple[Tensor, Tensor, Tensor]:
        output = self.model(images.float() / 255.0)
        heads = (output,) if isinstance(output, Tensor) else output
        focal, tversky = self.criterion(heads, targets)
        # Only the total participates in AOTAutograd's compiled backward.
        return focal.detach(), tversky.detach(), focal + tversky


class CompiledTrainingObjective(TrainingObjective):
    @torch.compile(mode="reduce-overhead", fullgraph=True, dynamic=False)
    def forward(self, images: Tensor, targets: tuple[Tensor, ...]) -> tuple[Tensor, Tensor, Tensor]:
        return super().forward(images, targets)
