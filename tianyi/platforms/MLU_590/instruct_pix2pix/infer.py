"""Edit a source image with InstructPix2Pix on MLU590."""

from functools import partial
from pathlib import Path

from torch import cat
from torch.nn import functional as F

from tianyi.models.image_to_image import run_cli
from tianyi.models.instruct_edit import edit, load_pipeline
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/instruct_pix2pix/config.json"
SDPA = F.scaled_dot_product_attention


def vae_chunked_attention(
    query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, **kwargs
):
    rows = query.shape[-2]
    options = {"dropout_p": dropout_p, "is_causal": is_causal, **kwargs}
    if (
        query.device.type != "mlu"
        or query.shape != (1, 1, rows, 512)
        or query.shape != key.shape
        or query.shape != value.shape
        or rows * rows * 4 <= 8 << 30
        or dropout_p
        or is_causal
    ):
        return SDPA(query, key, value, attn_mask=attn_mask, **options)

    chunks = []
    for start in range(0, rows, 1024):
        stop = start + 1024
        mask = attn_mask
        if mask is not None and mask.ndim >= 2 and mask.shape[-2] == rows:
            mask = mask[..., start:stop, :]
        chunks.append(
            SDPA(query[..., start:stop, :], key, value, attn_mask=mask, **options)
        )
    return cat(chunks, dim=-2)


if __name__ == "__main__":
    set_precision()
    F.scaled_dot_product_attention = vae_chunked_attention
    run_cli(
        partial(load_pipeline, device="mlu:0"),
        partial(edit, device="mlu:0"),
        CONFIG,
        __doc__,
    )
