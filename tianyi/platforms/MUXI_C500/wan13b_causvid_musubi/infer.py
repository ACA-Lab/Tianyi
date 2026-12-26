"""Run the four-step Wan 1.3B CausVid adapter on MetaX C500."""

from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch

from tianyi.models.video_diffusion import run_cli, write_rounded_video
from tianyi.models.wan13b_causvid_musubi import infer
from tianyi.platforms.MUXI_C500.wan_alpha_native import projections


def attention(forward, *args, **kwargs):
    with patch.object(torch, "matmul", projections.attention):
        return forward(*args, **kwargs)


def load_pipeline(config):
    pipe = infer.load_pipeline(config)
    # The A100 benchmark casts the full transformer after merging CausVid.
    pipe.transformer.to(dtype=torch.bfloat16)
    for block in pipe.text_encoder.encoder.block:
        attn = block.layer[0].SelfAttention
        attn.forward = partial(attention, attn.forward)
        for layer in (attn.q, attn.k, attn.v, attn.o):
            layer.forward = partial(projections.split_linear, layer, 1408)
        dense = block.layer[1].DenseReluDense
        for layer in (dense.wi_0, dense.wi_1):
            layer.forward = partial(projections.split_linear, layer, 4096)
        dense.wo.forward = partial(projections.split_linear, dense.wo, 3456)
    pipe.transformer.patch_embedding.register_forward_hook(projections.project_patches)
    return pipe


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(infer.__file__).with_name("config.json"),
        save_video=write_rounded_video,
    )
