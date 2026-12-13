"""Inference-only fusions for the Muon model variants."""

from copy import deepcopy

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .model import MuonUpBlock, SingleLiteNetPlus, SwiGLU, TwinLiteNetPlus

__all__ = ["CompiledInference", "fuse_for_inference"]


class CompiledInference(nn.Module):
    """Compile only the model forward, after optional fusion and dtype conversion."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    @torch.compile(mode="reduce-overhead")
    def forward(self, x: Tensor) -> Tensor | tuple[Tensor, Tensor]:
        return self.model(x)


class _FusedSwiGLU(nn.Module):
    def __init__(self, block: SwiGLU) -> None:
        super().__init__()
        self.gate_value = block.gate
        self.gate_value.out_features += block.value.out_features
        self.gate_value.weight = nn.Parameter(
            torch.cat((block.gate.weight, block.value.weight), dim=0),
            requires_grad=block.gate.weight.requires_grad or block.value.weight.requires_grad,
        )
        self.proj = block.proj

    def forward(self, x: Tensor) -> Tensor:
        gate, value = self.gate_value(x).chunk(2, dim=-1)
        return self.proj(F.silu(gate) * value)


@torch.no_grad()
def fuse_for_inference(model: nn.Module) -> nn.Module:
    """Return a fused eval copy of a Muon model after loading its checkpoint."""
    if not isinstance(model, (SingleLiteNetPlus, TwinLiteNetPlus)):
        raise ValueError("Inference fusion requires a Muon model")
    if any(module.training for module in model.modules()):
        raise ValueError("Inference fusion requires the entire model to be in eval mode")

    fused = deepcopy(model)
    for module in list(fused.modules()):
        if isinstance(module, MuonUpBlock) and not module.residual_folded:
            # GroupNorm is input-dependent; only fold the identity tap.
            kh, kw = module.spatial.kernel_size
            module.spatial.weight[:, 0, kh // 2, kw // 2].add_(1)
            module.residual_folded = True
        for name, child in module.named_children():
            if isinstance(child, SwiGLU):
                setattr(module, name, _FusedSwiGLU(child))

    return fused.eval()
