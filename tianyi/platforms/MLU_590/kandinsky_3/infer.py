"""Generate images with Kandinsky 3 on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.text_to_image import run_cli

CONFIG = Path(__file__).resolve().parents[3] / "models/kandinsky_3/config.json"


def group_norm(layer, original, value):
    if value.device.type != "mlu" or value.shape[-2:] != (512, 512):
        return original(value)

    from torch.nn.functional import group_norm as normalize

    return normalize(
        value.cpu(), layer.num_groups, layer.weight.cpu(), layer.bias.cpu(), layer.eps
    ).to(value.device)


def load_pipeline(config):
    for module in ("deepspeed", "xformers", "transformer_engine"):
        sys.modules[module] = None

    import torch_mlu  # noqa: F401

    from tianyi.models.kandinsky_3.infer import load_pipeline as load_kandinsky

    pipe = load_kandinsky(config, device="mlu:0")
    # Only the final MoVQ block and output norm need FP16 reductions on CPU.
    decoder = pipe.movq.decoder
    norms = [
        norm
        for block in decoder.up_blocks[3].resnets
        for norm in (block.norm1, block.norm2)
    ]
    for norm in [*norms, decoder.conv_norm_out]:
        layer = norm.norm_layer
        layer.forward = partial(group_norm, layer, layer.forward)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
