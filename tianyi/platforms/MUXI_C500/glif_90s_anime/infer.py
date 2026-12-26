"""Generate images with the 90s Anime Art LoRA on MetaX C500."""

from pathlib import Path
from unittest.mock import patch

import torch
from diffusers.models.transformers import transformer_flux

from tianyi.models.flux_lora_fp16 import load_pipeline
from tianyi.models.glif_90s_anime import infer
from tianyi.models.text_to_image import run_cli


def attention(query, key, value, *, attn_mask=None, backend=None, parallel_config=None):
    # Tile only the query axis so each token attends to the full sequence.
    q, k, v = (tensor.transpose(1, 2).float() for tensor in (query, key, value))
    output = torch.empty_like(
        q, dtype=query.dtype, memory_format=torch.contiguous_format
    )
    scale = q.size(-1) ** -0.5
    for start in range(0, q.size(2), 1024):
        block = slice(start, start + 1024)
        scores = q[:, :, block] @ k.transpose(-1, -2)
        weights = scores.mul_(scale).softmax(dim=-1)
        output[:, :, block] = weights @ v
    return output.transpose(1, 2)


if __name__ == "__main__":
    with patch.object(transformer_flux, "dispatch_attention_fn", attention):
        run_cli(load_pipeline, Path(infer.__file__).with_name("config.json"), __doc__)
