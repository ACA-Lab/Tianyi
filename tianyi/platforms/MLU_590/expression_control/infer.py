"""Run the ExpressionControl happy LoRA on FLUX.2 Klein 9B with MLU590."""

from functools import partial, wraps
from pathlib import Path
from unittest.mock import patch

import torch.nn.functional as F
from torch.nn.functional import scaled_dot_product_attention

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.flux_lora_philox import generate
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def masked_attention(
    query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None
):
    if attn_mask is None or not attn_mask.is_floating_point() or is_causal or dropout_p:
        return scaled_dot_product_attention(
            query, key, value, attn_mask, dropout_p, is_causal, scale=scale
        )
    # Qwen3 supplies an additive mask that already includes causal masking.
    scores = query.float() @ key.float().transpose(-1, -2)
    scores = scores * (scale or query.size(-1) ** -0.5) + attn_mask.float()
    return (scores.softmax(dim=-1) @ value.float()).to(query.dtype)


def load_pipeline(config):
    prepare_runtime()
    from tianyi.models.flux2_klein.model import load_pipeline as load_klein
    from tianyi.platforms.MLU_590.flux2_klein import use_cpu_positions

    use_cpu_positions()
    pipe = load_klein(config, cpu_threads=4, offload_device="mlu:0")
    encode = pipe.text_encoder.forward

    @wraps(encode)
    def encode_text(*args, **kwargs):
        with patch.object(F, "scaled_dot_product_attention", masked_attention):
            return encode(*args, **kwargs)

    pipe.text_encoder.forward = encode_text
    return pipe


if __name__ == "__main__":
    model = Path(__file__).resolve().parents[3] / "models/expression_control"
    run_cli(
        load_pipeline,
        model / "config.json",
        __doc__,
        generate=partial(generate, round_words=False),
        sampling_overrides={"generator_device": "mlu:0"},
    )
