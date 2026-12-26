"""Generate images with Ideogram 4 NF4 on MLU590."""

from pathlib import Path

import torch
from ideogram4.modeling_ideogram4 import Ideogram4MRoPE

from tianyi.models.ideogram4_native import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/ideogram_4_nf4/config.json"


def align_rotary_buffers(pipe, config, sampling):
    for model in (pipe.conditional_transformer, pipe.unconditional_transformer):
        rope = model.rotary_emb
        with torch.device("cpu"):
            original = Ideogram4MRoPE(
                rope.head_dim, model.config.rope_theta, tuple(rope.mrope_section)
            )
        # The native NF4 loader rounds the transformer's rotary buffer to BF16.
        rope.inv_freq = original.inv_freq.to(dtype=torch.bfloat16).to(
            rope.inv_freq.device
        )

    text = pipe.text_encoder.language_model.rotary_emb
    del text.original_inv_freq
    text.register_buffer(
        "original_inv_freq", text.inv_freq.detach().clone(), persistent=False
    )


if __name__ == "__main__":
    set_precision()
    run_cli(
        CONFIG,
        __doc__,
        configure=align_rotary_buffers,
        device="mlu:0",
        checkpoint_source={
            "repo_id": "cocktailpeanut/ideogram-4-nf4",
            "revision": "4d1e30946e049807fd751d18ea5341e4c351ee75",
        },
    )
