"""Differentiable training region; keep checkpoint and optimizer ownership outside Dynamo."""

import torch
from torch import Tensor, nn
from torch._functorch import config as aot_config

from .losses import SegmentationLoss


@torch.compile(fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
def update_ema(averages: tuple[Tensor, ...], sources: tuple[Tensor, ...], updates: Tensor) -> None:
    """Update persistent EMA buffers without specializing on the step number."""
    updates.add_(1)
    # lerp(old, current, 1 - decay), rearranged to avoid subtracting near 1.
    weight = 0.0001 + 0.9999 * torch.exp(updates.float() / -2000.0)
    # Scalar-tensor foreach ops group the small tensors into fewer kernels
    # than Inductor's per-tensor decomposition of foreach_lerp_ with a list.
    torch._foreach_mul_(averages, 1.0 - weight)
    torch._foreach_add_(averages, torch._foreach_mul(sources, weight))


def split_parameters(model: nn.Module) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Keep normalization, LayerScale and additive offsets on AdamW."""
    muon, adamw = [], []
    for module in model.modules():
        for name, param in module.named_parameters(recurse=False):
            if not param.requires_grad:
                continue
            # gate_scale is a learned sigmoid slope, not a residual LayerScale.
            matrix = name == "gate_scale" or (name == "weight" and isinstance(
                module, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.ConvTranspose2d)
            ))
            (muon if matrix else adamw).append(param)
    return muon, adamw


def migrate_optimizer_states(checkpoint, model, matrices, other_params) -> None:
    """Reindex the old rank-based groups; never reinterpret Adam moments as Muon momentum."""
    old = {"muon": [], "adamw": []}
    for name, param in model.named_parameters():
        # Use the saved shape: legacy classifier kernels were four-dimensional.
        group = "muon" if checkpoint["state_dict"][name].ndim == 2 else "adamw"
        old[group].append(param)
    for name, params in (("muon", matrices), ("adamw", other_params)):
        saved = checkpoint["optimizers"][name]
        group, = saved["param_groups"]
        previous = dict(zip(old[name], group["params"], strict=True))
        saved["state"] = {
            i: saved["state"][previous[p]] for i, p in enumerate(params)
            if p in previous and previous[p] in saved["state"]
        }
        group["params"] = list(range(len(params)))


class MatrixMuon(torch.optim.Muon):
    """Train native kernels through persistent, storage-sharing matrix views."""

    def __init__(self, params, **kwargs):
        matrices = []
        self._aliases = []
        for param in params:
            if param.ndim == 2:
                matrices.append(param)
                continue
            # A row is one filter (one input channel for transposed convolution).
            # view, not reshape: never silently optimize a copy of the weights.
            matrix = param.detach().view(param.shape[0], -1)
            matrices.append(matrix)
            self._aliases.append((param, matrix))
        super().__init__(matrices, **kwargs)

    def prepare_grads(self) -> None:
        # Must precede GradScaler.step so overflow detection and unscaling see
        # the same matrices as Muon, even for channels-last convolution grads.
        for param, matrix in self._aliases:
            matrix.grad = None if param.grad is None else param.grad.reshape_as(matrix)

    def zero_grad(self, set_to_none: bool = True) -> None:
        super().zero_grad(set_to_none=set_to_none)
        for param, _ in self._aliases:
            if set_to_none:
                param.grad = None
            elif param.grad is not None:
                param.grad.detach().zero_()


class CompiledMuon(MatrixMuon):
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


class LowMemoryTrainingObjective(TrainingObjective):
    # Scope the budget to AOT partitioning, including generated BatchNorm
    # buffer copies that a region inside forward would not cover.
    @aot_config.patch(activation_memory_budget=0.5)
    @torch.compile(fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
    def forward(self, images: Tensor, targets: tuple[Tensor, ...]) -> tuple[Tensor, Tensor, Tensor]:
        return super().forward(images, targets)


class CompiledTrainingObjective(TrainingObjective):
    @torch.compile(mode="reduce-overhead", fullgraph=True, dynamic=False)
    def forward(self, images: Tensor, targets: tuple[Tensor, ...]) -> tuple[Tensor, Tensor, Tensor]:
        return super().forward(images, targets)
