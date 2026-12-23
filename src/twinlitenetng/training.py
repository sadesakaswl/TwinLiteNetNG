"""Differentiable training region; keep checkpoint and optimizer ownership outside Dynamo."""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .data import PAD_ROWS
from .settings import Hyperparameters, TaskSelection, selected_tasks


class SegmentationLoss(nn.Module):
    """Sum one-vs-rest focal and multiclass Tversky losses across active heads."""

    def __init__(self, hyp: Hyperparameters, task: TaskSelection, *, ignore_missing_da: bool = False) -> None:
        super().__init__()
        self.hyp = hyp
        self.heads = tuple(
            (hyp.alpha1, hyp.gamma1, ignore_missing_da) if head == "DA" else (hyp.alpha2, hyp.gamma2, False)
            for head in selected_tasks(task)
        )

    def forward(self, logits: tuple[Tensor, ...], targets: tuple[Tensor, ...]) -> tuple[Tensor, Tensor]:
        focal_losses, tversky_losses = [], []
        for prediction, target, (alpha, gamma, allow_missing) in zip(logits, targets, self.heads, strict=True):
            prediction = prediction[:, :, PAD_ROWS:-PAD_ROWS].float()
            target = target.float()
            if allow_missing:
                # The entire sample is either one-hot or all zeros. Check one pixel.
                valid = target[:, :, :1, :1].sum(dim=1, keepdim=True)
                negative = valid - target
            else:
                negative = 1 - target
            bce = F.binary_cross_entropy_with_logits(prediction, target, reduction="none")
            weight = self.hyp.alpha3 * target + (1 - self.hyp.alpha3) * negative
            dims = (0, 2, 3)
            focal = (1 - (-bce).exp()).pow(self.hyp.gamma3) * bce * weight
            if allow_missing:
                labeled = valid.sum()
                count = labeled.clamp_min(1) * target.shape[-2] * target.shape[-1]
                focal_losses.append((focal.sum(dims) / count).sum())
            else:
                focal_losses.append(focal.mean(dims).sum())

            probability = prediction.softmax(dim=1)
            overlap = (probability * target).sum(dims)
            fp = (probability * negative).sum(dims)
            fn = ((1 - probability) * target).sum(dims)
            score = overlap / (overlap + alpha * fp + (1 - alpha) * fn).clamp_min(1e-7)
            error = ((1 - score) * (target.sum(dims) > 0)).mean()
            if allow_missing:
                # Avoid differentiating 0**gamma when the batch has no DA labels.
                error = torch.where(labeled > 0, error, 1.0)
                tversky_losses.append(torch.where(labeled > 0, error.pow(gamma), 0.0))
            else:
                tversky_losses.append(error.pow(gamma))
        return torch.stack(focal_losses).sum(), torch.stack(tversky_losses).sum()


@torch.compile(mode="max-autotune", fullgraph=True, dynamic=False)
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
                module, (nn.Linear, nn.Conv1d, nn.Conv2d)
            ))
            (muon if matrix else adamw).append(param)
    return muon, adamw


class MatrixMuon(torch.optim.Muon):
    """Train native kernels through persistent, storage-sharing matrix views."""

    def __init__(self, params, **kwargs):
        matrices = []
        self._aliases = []
        for param in params:
            if param.ndim == 2:
                matrices.append(param)
                continue
            # A row is one filter.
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
    @torch.compile(mode="max-autotune", fullgraph=True, dynamic=False)
    def step(self, closure=None):
        return super().step(closure)


class TrainingObjective(nn.Module):
    def __init__(self, model: nn.Module, criterion: SegmentationLoss) -> None:
        super().__init__()
        self.model = model
        self.criterion = criterion

    @torch.compile(mode="max-autotune", fullgraph=True, dynamic=False)
    def compiled(self, images, targets):
        return self(images, targets)

    def forward(self, images: Tensor, targets: tuple[Tensor, ...]) -> tuple[Tensor, Tensor, Tensor]:
        output = self.model(images.float() / 255.0)
        heads = (output,) if isinstance(output, Tensor) else output
        focal, tversky = self.criterion(heads, targets)
        # Only the total participates in AOTAutograd's compiled backward.
        return focal.detach(), tversky.detach(), focal + tversky
