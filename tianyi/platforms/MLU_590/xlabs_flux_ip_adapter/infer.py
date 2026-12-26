"""Condition FLUX.1-dev on four XLabs IP-Adapter tokens and a text prompt."""

from pathlib import Path
from types import MethodType

import torch

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590 import xlabs_ip_adapter
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def clip_attention(
    self, hidden_states, attention_mask=None, causal_attention_mask=None, **kwargs
):
    batch, length, width = hidden_states.shape
    heads = (batch, length, self.num_heads, self.head_dim)
    query, key, value = (
        projection(hidden_states).reshape(heads).transpose(1, 2)
        for projection in (self.q_proj, self.k_proj, self.v_proj)
    )
    scores = query.float() @ key.float().transpose(-2, -1) * self.scale
    for mask in (causal_attention_mask, attention_mask):
        if mask is not None:
            scores = scores + mask.float()

    # Round the unnormalized weights to BF16 per 64 keys, keeping sums in FP32.
    peak = None
    total = weighted = 0
    for block, values in zip(
        scores.split(64, dim=-1), value.split(64, dim=-2), strict=True
    ):
        maximum = block.amax(-1, keepdim=True)
        if peak is None:
            peak = maximum
        new_peak = torch.maximum(peak, maximum)
        rescale = (peak - new_peak).exp()
        weights = (block - new_peak).exp()
        weighted = weighted * rescale + weights.to(value.dtype).float() @ values.float()
        total = total * rescale + weights.sum(-1, keepdim=True)
        peak = new_peak

    context = (weighted / total).to(value.dtype)
    return self.out_proj(context.transpose(1, 2).reshape(batch, length, width)), None


def load_pipeline(config):
    pipe = xlabs_ip_adapter.load_pipeline(config)
    for layer in pipe.clip.encoder.text_model.encoder.layers:
        layer.self_attn.forward = MethodType(clip_attention, layer.self_attn)
    return pipe


if __name__ == "__main__":
    prepare_runtime()
    from tianyi.models.xlabs_ip_adapter import generate

    models = Path(__file__).resolve().parents[3] / "models"
    run_cli(
        load_pipeline, generate, models / "xlabs_flux_ip_adapter/config.json", __doc__
    )
