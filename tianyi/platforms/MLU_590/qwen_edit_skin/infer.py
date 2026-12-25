"""Restore skin detail with Qwen Image Edit 2509 on MLU590."""

import sys
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def joint_attention(query, key, value, *, attn_mask, **kwargs):
    query, key, value = (x.transpose(1, 2) for x in (query, key, value))
    scale = query.size(-1) ** -0.5
    keys = key.transpose(-2, -1)
    # Only split the queries. Each row attends to the full text and image sequence.
    chunks = []
    for part in query.split(512, dim=-2):
        scores = (part @ keys) * scale
        if attn_mask is not None:
            scores.masked_fill_(~attn_mask, float("-inf"))
        chunks.append(scores.softmax(dim=-1) @ value)
    return torch.cat(chunks, dim=-2).transpose(1, 2)


if __name__ == "__main__":
    for name in ("apex", "bitsandbytes", "deepspeed", "transformer_engine", "xformers"):
        sys.modules[name] = None

    from diffusers.models.transformers import transformer_qwenimage

    from tianyi.models.qwen_edit_skin import infer

    set_precision()
    with patch.object(transformer_qwenimage, "dispatch_attention_fn", joint_attention):
        run_cli(
            partial(infer.load_pipeline, device="mlu:0"),
            infer.edit,
            Path(infer.__file__).with_name("config.json"),
            __doc__,
        )
