"""Generate Ghibli Zeroscope videos with MotionDirector on MetaX C500."""

from types import MethodType
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch import randn_like
from torch.nn.functional import scaled_dot_product_attention
from transformers.models.clip.modeling_clip import CLIPAttention
from utils.infer_utils.latent_utils import prepare_input_latents

from tianyi.models.ghibli_zeroscope_motiondirector import infer
from tianyi.models.ghibli_zeroscope_motiondirector.infer import load_pipeline
from tianyi.platforms.MUXI_C500.ghibli_zeroscope_motiondirector.noise import video_noise


def draw_noise(latents, *, dtype):
    # Advance the device generator before mixing the reconstructed draw.
    randn_like(latents, dtype=dtype)
    return torch.from_numpy(video_noise(torch.cuda.initial_seed())).to(latents.device)


def prepare_latents(*args, **kwargs):
    with patch.object(torch, "randn_like", draw_noise):
        return prepare_input_latents(*args, **kwargs)


def temporal_attention(
    query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, **kwargs
):
    if not (
        query.ndim == 4
        and query.shape == key.shape == value.shape
        and query.size(-2) == 16
        and query.dtype == key.dtype == value.dtype == torch.float16
        and attn_mask is None
        and not dropout_p
        and not is_causal
        and not kwargs
    ):
        return scaled_dot_product_attention(
            query, key, value, attn_mask, dropout_p, is_causal, **kwargs
        )

    scale = query.size(-1) ** -0.5
    output = []
    with torch.autocast("cuda", enabled=False):
        for q, k, v in zip(
            query.split(512), key.split(512), value.split(512), strict=True
        ):
            scores = (q.float() @ k.float().transpose(-1, -2)) * scale
            output.append((scores.softmax(-1) @ v.float()).half())
    return torch.cat(output)


def load_c500(config):
    pipe, cached_latents = load_pipeline(config)
    for layer in pipe.text_encoder.text_model.encoder.layers:
        attention = layer.self_attn
        attention.forward = MethodType(CLIPAttention.forward, attention)
    return pipe, cached_latents


if __name__ == "__main__":
    with (
        patch.object(infer, "load_pipeline", load_c500),
        patch.object(infer, "prepare_input_latents", prepare_latents),
        patch.object(F, "scaled_dot_product_attention", temporal_attention),
    ):
        infer.main()
