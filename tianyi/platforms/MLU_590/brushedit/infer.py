"""Edit images with BrushEdit on MLU590."""

import sys
from functools import partial
from pathlib import Path

import torch
from torch.nn.functional import scaled_dot_product_attention
from torch.overrides import TorchFunctionMode

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


class BrushEditAttention(TorchFunctionMode):
    """Bound the MLU attention score workspace by splitting queries."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is not scaled_dot_product_attention:
            return func(*args, **kwargs)
        query, key, value = args[:3]
        rows = query.shape[-2]
        elements_per_row = query.numel() // (query.shape[-1] * rows) * key.shape[-2]
        if query.device.type != "mlu" or rows * elements_per_row <= 256 << 20:
            return func(*args, **kwargs)
        mask = args[3] if len(args) > 3 else kwargs.get("attn_mask")
        dropout = args[4] if len(args) > 4 else kwargs.get("dropout_p", 0.0)
        causal = args[5] if len(args) > 5 else kwargs.get("is_causal", False)
        if mask is not None or dropout or causal:
            return func(*args, **kwargs)
        chunk_size = max(1, (64 << 20) // elements_per_row)
        return torch.cat(
            [
                func(chunk, key, value, *args[3:], **kwargs)
                for chunk in query.split(chunk_size, dim=-2)
            ],
            dim=-2,
        )


if __name__ == "__main__":
    for backend in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None
    from tianyi.models.brushedit import infer

    set_precision()
    with BrushEditAttention():
        run_cli(
            partial(infer.load_pipeline, device="mlu"),
            partial(infer.edit, device="mlu"),
            Path(infer.__file__).with_name("config.json"),
            __doc__,
        )
