"""FP32 losses for the RGB comparison. Return total and its two terms."""
import torch
from torch.nn import functional as F


EXPERIMENT_LOSSES = {
    "SF-RGB-T01": "ce-dice",
    "SF-RGB-T02": "focal-dice",
    "SF-RGB-T03": "ce-tversky",
    "SF-RGB-T04": "size-aware-ce-dice",
}


def segmentation_terms(logits, target, loss, weights=None, *, gamma=2, alpha_fp=.3, beta_fn=.7, smoothing=.5):
    if loss not in EXPERIMENT_LOSSES.values():
        raise ValueError(f"Unknown loss: {loss}")
    with torch.autocast(logits.device.type, enabled=False):
        logits = logits.float()
        foreground = logits.softmax(dim=1)[:, 1]
        tp = (foreground * target).sum()
        if loss == "ce-tversky":
            fp = (foreground * (1 - target.float())).sum()
            fn = ((1 - foreground) * target).sum()
            overlap = 1.0 - (tp + smoothing) / (tp + alpha_fp * fp + beta_fn * fn + smoothing)
        else:
            overlap = 1.0 - (2.0 * tp + 1.0) / (foreground.sum() + target.sum() + 1.0)

        if loss == "focal-dice":
            ce = F.cross_entropy(logits, target.long(), reduction="none")
            # exp(-CE) is p_t. expm1 preserves precision near p_t=1.
            pixel = ((-torch.expm1(-ce)).pow(gamma) * ce).mean()
        elif loss == "size-aware-ce-dice":
            if weights is None or weights.shape != target.shape:
                raise ValueError("Size-aware loss requires a weight map matching the target")
            ce = F.cross_entropy(logits, target.long(), reduction="none")
            weights = weights.float()
            pixel = (weights * ce).sum() / weights.sum()
        else:
            pixel = F.cross_entropy(logits, target.long())
    return pixel + overlap, pixel, overlap
