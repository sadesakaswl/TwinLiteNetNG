"""Differentiable training region; keep checkpoint and optimizer ownership outside Dynamo."""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .data import PAD_ROWS
from .settings import Hyperparameters, TaskSelection, selected_tasks


class SegmentationLoss(nn.Module):
    """Sum one-vs-rest focal and multiclass Tversky losses across active heads."""

    def __init__(self, hyp: Hyperparameters, task: TaskSelection) -> None:
        super().__init__()
        self.hyp = hyp
        self.heads = tuple(
            (hyp.alpha1, hyp.gamma1) if head == "DA" else (hyp.alpha2, hyp.gamma2)
            for head in selected_tasks(task)
        )

    def forward(
        self, logits: tuple[Tensor, ...], targets: tuple[Tensor, ...], *, masked_da: bool = False,
    ) -> tuple[Tensor, Tensor]:
        focal_losses, tversky_losses = [], []
        for i, (prediction, target, (alpha, gamma)) in enumerate(zip(logits, targets, self.heads, strict=True)):
            prediction = prediction[:, :, PAD_ROWS:-PAD_ROWS].float()
            target = target.float()
            # Ignored IDD pixels have neither a foreground nor a background label.
            valid = target.sum(1, keepdim=True) if masked_da and i == 0 else None
            negative = (valid if valid is not None else 1) - target
            bce = F.binary_cross_entropy_with_logits(prediction, target, reduction="none")
            weight = self.hyp.alpha3 * target + (1 - self.hyp.alpha3) * negative
            dims = (0, 2, 3)
            focal = (1 - (-bce).exp()).pow(self.hyp.gamma3) * bce * weight
            focal_losses.append(focal.mean(dims).sum() if valid is None else focal.sum() / valid.sum().clamp_min(1))

            probability = prediction.softmax(dim=1)
            overlap = (probability * target).sum(dims)
            fp = (probability * negative).sum(dims)
            fn = ((1 - probability) * target).sum(dims)
            score = overlap / (overlap + alpha * fp + (1 - alpha) * fn).clamp_min(1e-7)
            error = ((1 - score) * (target.sum(dims) > 0)).mean()
            tversky_losses.append(error.pow(gamma))
        return torch.stack(focal_losses).sum(), torch.stack(tversky_losses).sum()


# EMA mutates persistent input buffers, which CUDA Graph replay cannot capture here.
@torch.compile(mode="max-autotune-no-cudagraphs", fullgraph=True, dynamic=False)
def update_ema(averages: tuple[Tensor, ...], sources: tuple[Tensor, ...], updates: Tensor) -> None:
    """Update persistent EMA buffers without specializing on the step number."""
    updates.add_(1)
    # lerp(old, current, 1 - decay), rearranged to avoid subtracting near 1.
    weight = 0.0001 + 0.9999 * torch.exp(updates.float() / -2000.0)
    # Scalar-tensor foreach ops group the small tensors into fewer kernels
    # than Inductor's per-tensor decomposition of foreach_lerp_ with a list.
    torch._foreach_mul_(averages, 1.0 - weight)
    torch._foreach_add_(averages, torch._foreach_mul(sources, weight))


def lane_negative_loss(logits: Tensor, mask: Tensor) -> Tensor:
    # Focal loss for background only: emphasize confident false lane predictions.
    ll = logits[:, :, PAD_ROWS:-PAD_ROWS].float()
    margin = ll[:, 1] - ll[:, 0]
    penalty = margin.sigmoid().square() * F.softplus(margin)
    return (penalty * mask).sum() / mask.sum().clamp_min(1)


class TrainingObjective(nn.Module):
    def __init__(self, model: nn.Module, criterion: SegmentationLoss) -> None:
        super().__init__()
        self.model = model
        self.criterion = criterion

    @torch.compile(mode="max-autotune", fullgraph=True, dynamic=False)
    def compiled(self, images, targets, negatives=None, idd=None):
        return self(images, targets, negatives, idd)

    def forward(
        self, images: Tensor, targets: tuple[Tensor, ...], negatives: tuple[Tensor, Tensor] | None = None,
        idd: tuple[Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, Tensor]:
        bdd_count = images.shape[0]
        if idd is not None:
            images = torch.cat((images, idd[0]))
            targets = (torch.cat((targets[0], idd[1])), *targets[1:])
        count = images.shape[0]
        if negatives is not None:
            images = torch.cat((images, negatives[0]))
        # Keep the loss reductions and backward outside autocast, including on eager tail batches.
        with torch.autocast("cuda", dtype=torch.float16, enabled=images.is_cuda):
            output = self.model(images.float() / 255.0)
        heads = (output,) if isinstance(output, Tensor) else output
        if negatives is not None:
            # LL is the last head for both supported tasks (both and LL).
            penalty = lane_negative_loss(heads[-1][count:], negatives[1])
            heads = tuple(head[:count] for head in heads)
        if idd is not None and len(heads) == 2:
            heads = heads[0], heads[1][:bdd_count]
        focal, tversky = self.criterion(heads, targets, masked_da=idd is not None)
        if negatives is not None:
            focal = focal + 0.1 * penalty
        # Only the total participates in AOTAutograd's compiled backward.
        loss = focal + tversky
        return loss, torch.stack((loss.detach(), focal.detach(), tversky.detach()))
