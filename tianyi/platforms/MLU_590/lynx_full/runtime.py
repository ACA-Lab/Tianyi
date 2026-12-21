"""Lynx Full transformer placement and rotary embeddings on MLU590."""

import torch

from tianyi.platforms.MLU_590.wan_rotary_stream import streamed_rotation

rotate = streamed_rotation()


def apply_rotary_emb(hidden_states, freqs):
    values = hidden_states.transpose(1, 2).contiguous()
    phases = freqs.reshape(values.shape[1], 1, -1)
    return rotate(values, phases, 2048).transpose(1, 2)


def placement(transformer):
    cards = torch.mlu.device_count()
    if cards not in (1, 2) or len(transformer.blocks) != 40:
        raise ValueError("Lynx Full requires 40 transformer blocks and one or two MLUs")

    # Match the block split recorded for the single- and dual-card runs.
    first = torch.device("mlu:0")
    last = "cpu" if cards == 1 else torch.device("mlu:1")
    split = 22 if cards == 1 else 19
    mapping = dict.fromkeys(
        ("scale_shift_table", "rope", "patch_embedding", "condition_embedder"), first
    )
    for i in range(len(transformer.blocks)):
        mapping[f"blocks.{i}"] = first if i < split else last
    mapping["norm_out"] = mapping["proj_out"] = last
    return mapping
