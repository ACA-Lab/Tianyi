"""Generate a clip with LTX-Video 0.9.7 Dev and its spatial upscaler."""

from pathlib import Path
from types import MethodType

import torch
import torch.nn.functional as F

from tianyi.platforms.MLU_590.ltx_video import use_cpu_rotary_tables
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def t5_norm(layer, hidden_states):
    x = hidden_states.float()
    eps = layer.variance_epsilon if hasattr(layer, "variance_epsilon") else layer.eps
    normalized = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
    return layer.weight * normalized.bfloat16()


def t5_output(layer, x):
    # The 10,240-channel projection rounds each partial sum to BF16.
    total = None
    for start in range(0, x.shape[-1], 3456):
        cols = slice(start, start + 3456)
        part = F.linear(x[..., cols].float(), layer.weight[:, cols].float())
        total = (part if total is None else total.float() + part).bfloat16()
    return total


def prepare_pipeline(pipe):
    use_cpu_rotary_tables(pipe)
    encoder = pipe.text_encoder.encoder
    for block in encoder.block:
        for layer in block.layer:
            norm = layer.layer_norm
            norm.forward = MethodType(t5_norm, norm)
        output = block.layer[1].DenseReluDense.wo
        output.forward = MethodType(t5_output, output)
    norm = encoder.final_layer_norm
    norm.forward = MethodType(t5_norm, norm)


if __name__ == "__main__":
    prepare_runtime()
    from tianyi.models.ltx_spatial_upsample import run_cli

    config = (
        Path(__file__).resolve().parents[3] / "models/ltx_video_097_dev/config.json"
    )
    run_cli(config, __doc__, device="mlu:0", prepare=prepare_pipeline)
