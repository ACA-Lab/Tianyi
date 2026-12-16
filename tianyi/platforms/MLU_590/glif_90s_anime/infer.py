"""Generate images with Glif’s 90s Anime Art LoRA on MLU590."""

from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime

CONFIG = Path(__file__).resolve().parents[3] / "models/glif_90s_anime/config.json"


def tiled_attention(
    query,
    key,
    value,
    *,
    attn_mask=None,
    backend=None,
    parallel_config=None,
    dropout_p=0.0,
    is_causal=False,
    scale=None,
):
    if attn_mask is not None or parallel_config is not None or dropout_p or is_causal:
        raise ValueError("Expected unmasked FLUX attention.")

    q, k, v = (x.transpose(1, 2).float() for x in (query, key, value))
    keys = k.transpose(-1, -2)
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    result = torch.empty_like(
        q, dtype=query.dtype, memory_format=torch.contiguous_format
    )
    # Every query block attends to all 4,352 tokens. Round only the final output.
    for start in range(0, q.size(2), 1024):
        block = slice(start, start + 1024)
        scores = q[:, :, block] @ keys
        scores.mul_(scale)
        result[:, :, block] = scores.softmax(-1) @ v
    return result.transpose(1, 2)


def transformer_forward(forward, *args, **kwargs):
    from diffusers.models.transformers import transformer_flux

    with patch.object(transformer_flux, "dispatch_attention_fn", tiled_attention):
        return forward(*args, **kwargs)


def load_pipeline(config):
    prepare_runtime()
    from tianyi.platforms.MLU_590.flux_lora_fp16 import load_pipeline as load_flux

    pipe = load_flux(config, cpu_offload=False, num_threads=4)
    pipe.transformer.forward = partial(transformer_forward, pipe.transformer.forward)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
