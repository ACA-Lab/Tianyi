"""Apply the main and motion-reference phases in complex128 on CPU."""

from functools import lru_cache

from tianyi.platforms.MLU_590.wan_rotary_stream import streamed_rotation


@lru_cache(maxsize=1)
def rotation():
    return streamed_rotation()


def apply_rotary_emb(hidden_states, freqs):
    values = hidden_states.transpose(1, 2).contiguous()
    phases = freqs[0].transpose(0, 1)
    rows = 32768 // values.shape[2]
    return rotation()(values, phases, rows).transpose(1, 2).contiguous()
