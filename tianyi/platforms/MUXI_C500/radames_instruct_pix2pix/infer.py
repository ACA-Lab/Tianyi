"""Edit a source image with Radames InstructPix2Pix on MetaX C500."""

from functools import partial
from pathlib import Path

import torch
from flash_attn import flash_attn_func
from torch.nn import functional as F
from torch.nn.functional import scaled_dot_product_attention

from tianyi.models.image_to_image import run_cli
from tianyi.models.radames_instruct_pix2pix import infer


def c500_attention(
    query,
    key,
    value,
    attn_mask=None,
    dropout_p=0.0,
    is_causal=False,
    *,
    scale=None,
    enable_gqa=False,
):
    if (
        query.ndim == key.ndim == value.ndim == 4
        and query.is_cuda
        and query.device == key.device == value.device
        and query.dtype == key.dtype == value.dtype == torch.float16
        and query.shape[-2:] == key.shape[-2:] == value.shape[-2:]
        and attn_mask is None
        and dropout_p == 0.0
        and not is_causal
        and not enable_gqa
    ):
        # The original image resolution can exceed the memory of math SDPA.
        q, k, v = (
            tensor.transpose(1, 2).contiguous() for tensor in (query, key, value)
        )
        softmax_scale = query.shape[-1] ** -0.5 if scale is None else scale
        return flash_attn_func(q, k, v, softmax_scale=softmax_scale).transpose(1, 2)
    return scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask,
        dropout_p,
        is_causal,
        scale=scale,
        enable_gqa=enable_gqa,
    )


if __name__ == "__main__":
    F.scaled_dot_product_attention = c500_attention
    run_cli(
        infer.load_pipeline,
        partial(infer.edit, transpose_exif=True),
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
