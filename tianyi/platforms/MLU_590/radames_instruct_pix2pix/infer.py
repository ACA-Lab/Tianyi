"""Edit source images with Radames InstructPix2Pix on MLU590."""

import sys
from functools import partial, wraps
from pathlib import Path

import torch
from torch.nn.functional import scaled_dot_product_attention
from torch.overrides import TorchFunctionMode

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

MODEL = Path(__file__).resolve().parents[3] / "models" / "radames_instruct_pix2pix"


class VAEAttention(TorchFunctionMode):
    """Keep VAE attention on MLU with a bounded query workspace."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is not scaled_dot_product_attention:
            return func(*args, **kwargs)

        query, key, value = args[:3]
        mask = args[3] if len(args) > 3 else kwargs.get("attn_mask")
        dropout = args[4] if len(args) > 4 else kwargs.get("dropout_p", 0.0)
        causal = args[5] if len(args) > 5 else kwargs.get("is_causal", False)
        if query.device.type != "mlu" or mask is not None or dropout or causal:
            return func(*args, **kwargs)

        tokens = query.shape[-2]
        bytes_per_row = query.shape[0] * query.shape[1] * key.shape[-2] * 4
        if tokens * bytes_per_row <= 8 << 30:
            return func(*args, **kwargs)

        rows = max(64, min(tokens, (6 << 30) // bytes_per_row)) // 64 * 64
        output = torch.empty_like(query)
        for start in range(0, tokens, rows):
            block = slice(start, start + rows)
            output[..., block, :] = func(
                query[..., block, :].contiguous(), key, value, *args[3:], **kwargs
            )
        return output


def bounded_attention(method):
    @wraps(method)
    def run(*args, **kwargs):
        with VAEAttention():
            return method(*args, **kwargs)

    return run


def load_radames(config):
    from tianyi.models.instruct_edit import load_pipeline

    pipe = load_pipeline(config, device="mlu:0")
    pipe.vae.encode = bounded_attention(pipe.vae.encode)
    pipe.vae.decode = bounded_attention(pipe.vae.decode)
    return pipe


if __name__ == "__main__":
    for backend in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None
    from tianyi.models.instruct_edit import edit

    set_precision()
    run_cli(
        load_radames,
        partial(edit, transpose_exif=True, device="mlu:0"),
        MODEL / "config.json",
        __doc__,
    )
