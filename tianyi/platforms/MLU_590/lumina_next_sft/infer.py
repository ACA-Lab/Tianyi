"""Generate images with Lumina-Next SFT on MLU590."""

import math
import sys
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn.functional import scaled_dot_product_attention

from tianyi.models.text_to_image import generate_image, run_cli
from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.lumina_next_sft import time_embedding
from tianyi.platforms.MLU_590.precision import set_precision


def attention(query, key, value, *args, **kwargs):
    if query.shape[-2] != 4096 or key.shape[-2] != 4096:
        return scaled_dot_product_attention(query, key, value, *args, **kwargs)

    # The 1024 × 1024 image has no padding. Accumulate its softmax in
    # reverse key order, rounding the unnormalized probabilities to BF16.
    with torch.autocast("mlu", enabled=False):
        scale = kwargs["scale"] * math.log2(math.e)
        query = query.float()
        peak = denominator = numerator = None
        for start in reversed(range(0, key.size(-2), 64)):
            tile = slice(start, start + 64)
            logits = query @ key[..., tile, :].float().transpose(-1, -2)
            maximum = logits.amax(-1, keepdim=True)
            if peak is not None:
                maximum = torch.maximum(peak, maximum)
                factor = torch.exp2((peak - maximum) * scale)
            weights = torch.exp2((logits - maximum) * scale)
            total = weights.sum(-1, keepdim=True)
            weighted = weights.bfloat16().float() @ value[..., tile, :].float()
            if peak is not None:
                total = denominator * factor + total
                weighted = numerator * factor + weighted
            peak, denominator, numerator = maximum, total, weighted
        return (numerator / denominator).bfloat16()


def generate(pipe, prompt, *, seed, **sampling):
    randn = torch.randn

    def draw(*args, **kwargs):
        noise = randn(*args, **kwargs)
        if noise.shape != (1, 4, 128, 128):
            return noise
        values, _ = normal_noise(seed, noise.numel(), positive_radius=True)
        return torch.from_numpy(values).reshape_as(noise).to(noise.device)

    with patch("torch.randn", draw):
        return generate_image(pipe, prompt, seed=seed, **sampling)


if __name__ == "__main__":
    set_precision()
    sys.modules.update(
        apex=None, deepspeed=None, transformer_engine=None, xformers=None
    )
    from lumina_next_t2i.utils.cli import load_model

    from tianyi.models import lumina_next

    def load_components(*args, **kwargs):
        components = load_model(*args, **kwargs)
        transformer = components[1]
        time_embedding.install(transformer.t_embedder)
        transformer.forward_with_cfg = patch(
            "torch.nn.functional.scaled_dot_product_attention", attention
        )(transformer.forward_with_cfg)
        return components

    with patch.object(lumina_next, "load_model", load_components):
        run_cli(
            lumina_next.load_pipeline,
            Path(__file__).resolve().parents[3] / "models/lumina_next_sft/config.json",
            __doc__,
            generate=generate,
            sampling_overrides={"generator_device": "mlu:0"},
        )
