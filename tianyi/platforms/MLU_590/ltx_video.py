"""Build LTX-Video rotary embeddings on CPU for MLU590."""

import torch


def use_cpu_rotary_tables(pipe):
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
