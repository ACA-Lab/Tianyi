"""Apply One-to-All's temporal and spatial rotations in complex128 on CPU."""

from dataclasses import dataclass

import torch

from tianyi.platforms.MLU_590.wan_rotary_stream import streamed_rotation

rotate = streamed_rotation()


@dataclass(frozen=True)
class Frequencies:
    # Keep the CPU grid out of Accelerate's tensor transfers.
    phase: torch.Tensor


def apply_rotary_emb(hidden_states, freqs, temporal_dim=0):
    phase = freqs.phase[0, 0, :, temporal_dim // 2 :].unsqueeze(1).contiguous()
    values = hidden_states[..., temporal_dim:].transpose(1, 2)
    result = rotate(values, phase, rows=4096).transpose(1, 2).contiguous()
    if temporal_dim:
        return torch.cat((hidden_states[..., :temporal_dim], result), dim=-1)
    return result
