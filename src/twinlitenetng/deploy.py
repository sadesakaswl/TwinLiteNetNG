"""Optional compilation of the inference forward pass."""

import torch
from torch import Tensor, nn

__all__ = ["CompiledInference"]


class CompiledInference(nn.Module):
    """Compile only the model forward, after loading weights and converting dtype."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    @torch.compile(mode="max-autotune", fullgraph=True, dynamic=True)
    def forward(self, x: Tensor) -> Tensor | tuple[Tensor, Tensor]:
        return self.model(x)
