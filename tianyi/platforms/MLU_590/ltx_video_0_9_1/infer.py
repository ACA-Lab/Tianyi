"""Generate video with the LTX-Video 0.9.1 Diffusers checkpoint on MLU590."""

from pathlib import Path

import torch

from tianyi.models.ltx_video_0_9_1.infer import load_pipeline as load_checkpoint
from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def load_pipeline(config):
    pipe = load_checkpoint(config)
    rope = pipe.transformer.rope
    original = rope.forward

    def forward(
        hidden_states,
        num_frames=None,
        height=None,
        width=None,
        rope_interpolation_scale=None,
        video_coords=None,
    ):
        # The original rotary function only uses hidden_states for batch size and device.
        batch = torch.empty((hidden_states.shape[0], 1), device="cpu")
        if rope_interpolation_scale is not None:
            rope_interpolation_scale = tuple(
                value.cpu() if torch.is_tensor(value) else value
                for value in rope_interpolation_scale
            )
        if video_coords is not None:
            video_coords = video_coords.cpu()
        tables = original(
            batch, num_frames, height, width, rope_interpolation_scale, video_coords
        )
        return tuple(table.to(hidden_states.device) for table in tables)

    rope.forward = forward
    return pipe


if __name__ == "__main__":
    set_precision()
    config = Path(__file__).resolve().parents[3] / "models/ltx_video_0_9_1/config.json"
    run_cli(load_pipeline, config, offload_device="mlu:0")
