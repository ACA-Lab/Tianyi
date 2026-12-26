"""Edit an RGB image with FLUX.1-dev Edit v0 on MLU590."""

from pathlib import Path
from types import MethodType
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch.nn.functional import scaled_dot_product_attention

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def t5_norm(self, hidden_states):
    # T5 rounds the normalized activations to BF16 before applying the weight.
    variance = hidden_states.float().pow(2).mean(-1, keepdim=True)
    normalized = hidden_states * torch.rsqrt(variance + self.eps)
    return self.weight * normalized.to(self.weight.dtype)


def load_pipeline(config):
    from tianyi.models.flux_dev_edit_v0 import infer

    pipe = infer.load_pipeline(config, device="mlu")
    encoder = pipe.text_encoder_2.encoder
    norms = [layer.layer_norm for block in encoder.block for layer in block.layer]
    for norm in [*norms, encoder.final_layer_norm]:
        norm.forward = MethodType(t5_norm, norm)

    positions = pipe.transformer.pos_embed.forward

    def cpu_positions(ids):
        return tuple(table.to(ids.device) for table in positions(ids.cpu()))

    pipe.transformer.pos_embed.forward = cpu_positions
    return pipe


def attention(
    query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, **kwargs
):
    # Split long VAE queries while keeping all keys and values in each call.
    if (
        query.size(-1) == 512
        and query.size(-2) > 8192
        and attn_mask is None
        and not dropout_p
        and not is_causal
    ):
        chunks = [
            scaled_dot_product_attention(q, key, value, **kwargs)
            for q in query.split(2048, dim=-2)
        ]
        return torch.cat(chunks, dim=-2)
    return scaled_dot_product_attention(
        query, key, value, attn_mask, dropout_p, is_causal, **kwargs
    )


def edit(pipe, request, sampling):
    from tianyi.models.flux_dev_edit_v0 import infer

    with patch.object(F, "scaled_dot_product_attention", attention):
        infer.edit(pipe, request, sampling)


if __name__ == "__main__":
    prepare_runtime()
    config = Path(__file__).resolve().parents[3] / "models/flux_dev_edit_v0/config.json"
    run_cli(load_pipeline, edit, config, __doc__)
