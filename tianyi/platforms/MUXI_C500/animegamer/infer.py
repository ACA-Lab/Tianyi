"""Generate first-turn AnimeGamer clips with the Qiqi checkpoints on C500."""

import os
from contextlib import contextmanager

import torch
import torch.nn.functional as F

from tianyi.models.animegamer.infer import main


def masked_attention(query, key, value, attn_mask, dropout_p=0.0, is_causal=False):
    # Keep the bidirectional mask and its softmax in FP32 until the BF16 projection.
    with torch.autocast("cuda", enabled=False):
        logits = query.float() @ key.float().transpose(-2, -1)
        logits = logits * query.size(-1) ** -0.5 + attn_mask.float()
        return (logits.softmax(-1) @ value.float()).to(query.dtype)


@contextmanager
def bidirectional_attention():
    attention = F.scaled_dot_product_attention
    F.scaled_dot_product_attention = masked_attention
    try:
        yield
    finally:
        F.scaled_dot_product_attention = attention


if __name__ == "__main__":
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    main()
