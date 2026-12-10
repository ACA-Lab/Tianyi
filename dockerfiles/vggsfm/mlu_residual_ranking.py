"""Preserve argmax(count + FP32_fraction) without unsupported MLU FP64 sum.

All released calculate_residual_indicator consumers only use row-wise argmax.
The FP32 fraction is in [0,1]; normalize exact-one carry, then select the
largest integer part followed by largest remaining fraction on MLU.
"""

import torch

CALLS = []


def argmax_equivalent_score(fraction, counts):
    assert fraction.device.type == counts.device.type == "mlu" and fraction.ndim == 2
    assert fraction.dtype == torch.float32
    assert (
        torch.isfinite(fraction).all().item()
        and (fraction >= 0).all().item()
        and (fraction <= 1).all().item()
    )
    carry = fraction == 1
    whole = counts + carry.to(counts.dtype)
    remainder = torch.where(carry, torch.zeros_like(fraction), fraction)
    largest = whole.max(dim=1, keepdim=True).values
    score = torch.where(whole == largest, remainder, -torch.ones_like(remainder))
    CALLS.append(
        dict(
            shape=list(fraction.shape),
            device=str(score.device),
            max_inliers=int(counts.max().item()),
            scope="same row argmax only; score values are not original FP64 sums",
        )
    )
    return score
