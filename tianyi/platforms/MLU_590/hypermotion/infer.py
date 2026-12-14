"""Generate X-Dance videos with HyperMotion on MLU590."""

from functools import partial
from pathlib import Path

import torch

from tianyi.models.hypermotion.infer import main
from tianyi.platforms.MLU_590.precision import set_precision


def forward_bf16(layer, original, table, *inputs, **kwargs):
    # MLU590 stores E4M3FN bytes but needs BF16 operands for this model.
    packed = []
    try:
        for param in layer.parameters(recurse=False):
            if param.dtype == torch.float8_e4m3fn:
                packed.append((param, param.data))
                codes = param.detach().view(torch.uint8).flatten().int()
                param.data = table.index_select(0, codes).view(param.shape)
        return original(*(value.bfloat16() for value in inputs), **kwargs)
    finally:
        for param, storage in packed:
            param.data = storage


def wrap_weights(transformer, dtype):
    codes = torch.arange(256, dtype=torch.uint8)
    table = codes.view(torch.float8_e4m3fn).to(dtype).to("mlu:0")
    for name, layer in transformer.named_modules():
        if (
            name
            and "embed_tokens" not in name
            and getattr(layer, "weight", None) is not None
        ):
            layer.forward = partial(forward_bf16, layer, layer.forward, table)


if __name__ == "__main__":
    torch.mlu.set_device(0)
    set_precision()
    main(
        device="mlu:0",
        wrap_weights=wrap_weights,
        source=Path("/opt/tianyi/hypermotion"),
    )
