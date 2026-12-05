"""Limit the SDPA workspace for the LTX guide mask on MLU590."""

from contextvars import ContextVar
from functools import wraps
from os import environ

GUIDE_ATTENTION = ContextVar("ltx_guide_attention", default=False)
LTX_GGUF = environ.get("TIANYI_MLU_LTX_GGUF") == "1"
LIMIT_GUIDE_ATTENTION = environ.get("TIANYI_MLU_LTX_LIMIT_GUIDE_ATTENTION") == "1"
LOGITS_BYTES = 256 * 1024**2


def track_guide_attention(attention):
    if not LIMIT_GUIDE_ATTENTION:
        return attention

    @wraps(attention)
    def attend(*args, **kwargs):
        token = GUIDE_ATTENTION.set(True)
        try:
            return attention(*args, **kwargs)
        finally:
            GUIDE_ATTENTION.reset(token)

    return attend


def limit_guide_sdpa(sdpa):
    if not LIMIT_GUIDE_ATTENTION:
        return sdpa

    @wraps(sdpa)
    def attend(q, k, v, *args, **kwargs):
        if not GUIDE_ATTENTION.get() or q.device.type != "mlu" or q.ndim != 4:
            return sdpa(q, k, v, *args, **kwargs)
        rows = max(1, LOGITS_BYTES // (q.shape[0] * q.shape[1] * k.shape[-2] * 4))
        if q.shape[-2] <= rows:
            return sdpa(q, k, v, *args, **kwargs)
        if args or kwargs.get("is_causal") or kwargs.get("dropout_p", 0.0):
            raise ValueError(
                "LTX guide attention requires non-causal SDPA without dropout"
            )
        mask = kwargs.pop("attn_mask", None)
        if mask is not None and mask.shape[-2] not in (1, q.shape[-2]):
            raise ValueError("LTX guide mask must broadcast or cover all query rows")
        output = q.new_empty((*q.shape[:-1], v.shape[-1]))
        for start in range(0, q.shape[-2], rows):
            stop = start + rows
            mask_part = mask
            if mask is not None and mask.shape[-2] != 1:
                mask_part = mask[..., start:stop, :]
            output[..., start:stop, :] = sdpa(
                q[..., start:stop, :], k, v, attn_mask=mask_part, **kwargs
            )
        return output

    return attend
