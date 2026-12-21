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
