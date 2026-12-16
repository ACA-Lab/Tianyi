"""Generate 161-frame clips with LTX-Video 0.9.5 on MLU590."""

import sys
from pathlib import Path

import torch

from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def load_pipeline(config):
    from diffusers import LTXPipeline

    from tianyi.models.diffusers_video_checkpoint import load_pipeline as load_video

    pipe = load_video(config, pipeline_class=LTXPipeline)
    positions = pipe.transformer.rope.forward

    def rotary_tables(
        hidden_states,
        num_frames=None,
        height=None,
        width=None,
        rope_interpolation_scale=None,
        video_coords=None,
    ):
        # The FP32 frequency grid only needs the batch size and coordinates.
        batch = torch.empty(
            hidden_states.size(0), dtype=hidden_states.dtype, device="cpu"
        )
        coords = video_coords.cpu() if video_coords is not None else None
        tables = positions(
            batch, num_frames, height, width, rope_interpolation_scale, coords
        )
        return tuple(table.to(hidden_states.device) for table in tables)

    pipe.transformer.rope.forward = rotary_tables
    return pipe


if __name__ == "__main__":
    prepare_runtime()
    for module in ("flash_attn", "bitsandbytes", "peft"):
        sys.modules[module] = None
    torch.set_num_threads(8)
    config = Path(__file__).resolve().parents[3] / "models/ltx_video_095/config.json"
    run_cli(load_pipeline, config, offload_device="mlu:0")
