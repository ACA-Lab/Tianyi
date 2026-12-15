"""Restore full-resolution photos with FLUX.1 Kontext on MetaX C500."""

from functools import partial
from pathlib import Path

import peft.tuners.lora.model as lora
import torch
from torch.nn import functional as F
from torch.nn.functional import scaled_dot_product_attention as sdpa

from tianyi.models.image_to_image import run_cli
from tianyi.models.kontext_dev.model import edit, load_pipeline
from tianyi.models.photo_restore_kontext import infer


def restore_attention(
    query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, **kwargs
):
    if (
        query.size(-2) > 30000
        and query.size(-2) == key.size(-2)
        and attn_mask is None
        and not dropout_p
        and not is_causal
    ):
        return torch.cat(
            [sdpa(block, key, value, **kwargs) for block in query.split(1024, dim=-2)],
            dim=-2,
        )
    return sdpa(query, key, value, attn_mask, dropout_p, is_causal, **kwargs)


if __name__ == "__main__":
    lora.is_bnb_available = lambda: False
    lora.is_bnb_4bit_available = lambda: False
    F.scaled_dot_product_attention = restore_attention
    run_cli(
        load_pipeline,
        partial(edit, prepare_image=None),
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
