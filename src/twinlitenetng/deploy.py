"""Inference-only fusions for the Muon model variants."""

from copy import deepcopy

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.utils.fusion import fuse_conv_bn_eval, fuse_linear_bn_eval

from .model import MuonUpBlock, SingleLiteNetPlus, SpatialLinear, SwiGLU, TwinLiteNetPlus

__all__ = ["CompiledInference", "fuse_for_inference"]


class CompiledInference(nn.Module):
    """Compile only the model forward, after optional fusion and dtype conversion."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    @torch.compile(mode="reduce-overhead")
    def forward(self, x: Tensor) -> Tensor | tuple[Tensor, Tensor]:
        return self.model(x)


def _fold_bn(
    layer: nn.Conv2d | nn.Linear, bn: nn.BatchNorm2d, *, residual: bool = False,
) -> nn.Conv2d | nn.Linear:
    dtype = layer.weight.dtype
    # Fold in float32 for reduced-precision weights, then round the result once.
    if dtype in (torch.float16, torch.bfloat16):
        layer.float()
        bn.float()

    if isinstance(layer, nn.Conv2d):
        if residual:
            # The center tap of each depthwise kernel implements the identity.
            kh, kw = layer.kernel_size
            layer.weight[:, 0, kh // 2, kw // 2].add_(1)
        fused = fuse_conv_bn_eval(layer, bn)
    else:
        fused = fuse_linear_bn_eval(layer, bn)
    return fused.to(dtype=dtype)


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
    if not isinstance(model, (SingleLiteNetPlus, TwinLiteNetPlus)) or not model.use_muon_decoder:
        raise ValueError("Inference fusion requires a Muon model")
    if any(module.training for module in model.modules()):
        raise ValueError("Inference fusion requires the entire model to be in eval mode")

    fused = deepcopy(model)
    stem = fused.encoder.level1
    if isinstance(stem.bn, nn.BatchNorm2d):
        stem.conv = _fold_bn(stem.conv, stem.bn)
        stem.bn = nn.Identity()

    for module in list(fused.modules()):
        if isinstance(module, SpatialLinear) and isinstance(module.norm, nn.BatchNorm2d):
            # BN sees the mix outputs as channels after movedim, so fold by output row.
            module.mix = _fold_bn(module.mix, module.norm)
            module.norm = nn.Identity()
        elif isinstance(module, MuonUpBlock) and not module.residual_folded:
            if isinstance(module.norm, nn.BatchNorm2d):
                module.spatial = _fold_bn(module.spatial, module.norm, residual=True)
                module.norm = nn.Identity()
            else:
                # GroupNorm is input-dependent; only fold the identity tap.
                kh, kw = module.spatial.kernel_size
                module.spatial.weight[:, 0, kh // 2, kw // 2].add_(1)
            module.residual_folded = True
        for name, child in module.named_children():
            if isinstance(child, SwiGLU):
                setattr(module, name, _FusedSwiGLU(child))

    return fused.eval()
