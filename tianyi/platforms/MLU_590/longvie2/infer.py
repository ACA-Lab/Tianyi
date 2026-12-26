"""Run LongVie2 with BF16 weights and complex128 rotary phases on MLU590."""

import argparse
import json
from pathlib import Path

import torch

from tianyi.models.longvie2.infer import generate
from tianyi.platforms.MLU_590.precision import set_precision
from tianyi.platforms.MLU_590.wan_rotary import phase_rotation

# DiffSynth uses the available memory at load time to place the Wan blocks.
A100_FREE_GIB = 38.9662


def install_position_math():
    from diffsynth.models import wan_video_dit, wan_video_dit_dual_control
    from diffsynth.pipelines import wan_video_new_longvie

    embed = wan_video_dit_dual_control.sinusoidal_embedding_1d
    rotate = phase_rotation()

    def time_embedding(dim, position):
        return embed(dim, position.cpu()).to(position.device)

    def rope_apply(x, freqs, num_heads):
        heads = x.unflatten(-1, (num_heads, -1))
        return rotate(heads, freqs).flatten(2)

    for module in (wan_video_dit, wan_video_dit_dual_control):
        module.sinusoidal_embedding_1d = time_embedding
        module.rope_apply = rope_apply
    wan_video_new_longvie.sinusoidal_embedding_1d = time_embedding


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=50)
    args = parser.parse_args()
    set_precision()
    torch.set_num_threads(4)
    install_position_math()
    generate(
        json.loads(args.requests.read_text()),
        args.steps,
        device="mlu:0",
        vram_limit=A100_FREE_GIB,
    )


if __name__ == "__main__":
    main()
