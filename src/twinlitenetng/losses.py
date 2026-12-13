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
        self.tversky = tuple(
            (hyp.alpha1, hyp.gamma1) if head == "DA" else (hyp.alpha2, hyp.gamma2)
            for head in selected_tasks(task)
        )

    def forward(self, logits: tuple[Tensor, ...], targets: tuple[Tensor, ...]) -> tuple[Tensor, Tensor]:
        focal_losses, tversky_losses = [], []
        for prediction, target, (alpha, gamma) in zip(logits, targets, self.tversky, strict=True):
            prediction = prediction[:, :, PAD_ROWS:-PAD_ROWS].float()
            if target.ndim == 3 and target.dtype == torch.bool:
                target = torch.stack((~target, target), dim=1)
            target = target.float()
            bce = F.binary_cross_entropy_with_logits(prediction, target, reduction="none")
            weight = self.hyp.alpha3 * target + (1 - self.hyp.alpha3) * (1 - target)
            dims = (0, 2, 3)
            focal_losses.append(((1 - (-bce).exp()).pow(self.hyp.gamma3) * bce * weight).mean(dims).sum())

            probability = prediction.softmax(dim=1)
            overlap = (probability * target).sum(dims)
            fp = (probability * (1 - target)).sum(dims)
            fn = ((1 - probability) * target).sum(dims)
            score = overlap / (overlap + alpha * fp + (1 - alpha) * fn).clamp_min(1e-7)
            tversky_losses.append(((1 - score) * (target.sum(dims) > 0)).mean().pow(gamma))
        return torch.stack(focal_losses).sum(), torch.stack(tversky_losses).sum()
