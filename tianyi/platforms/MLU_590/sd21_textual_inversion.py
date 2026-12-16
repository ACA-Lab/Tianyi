"""Load Stable Diffusion 2.1 textual inversion embeddings on MLU590."""

from functools import partial
from unittest.mock import patch

import torch
from torch.nn import functional as F

from tianyi.platforms.MLU_590.group_norm import use_centered_group_norm
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime
from tianyi.platforms.MLU_590.sdxl_philox import generate_from_first_draw
from tianyi.platforms.MLU_590.sdxl_philox import run as run_pipeline


def clip_attention(
    query, key, value, attn_mask, dropout_p=0.0, is_causal=False, *, scale
):
    if dropout_p or is_causal:
        raise ValueError("Expected CLIP inference with an explicit attention mask.")
    scores = query.float() @ key.float().transpose(-1, -2)
    scores = scores * scale + attn_mask.float()
    weights = (scores - scores.amax(-1, keepdim=True)).exp()
    # Only the product uses rounded weights. Keep the normalizer in FP32.
    result = weights.half().float() @ value.float()
    return (result / weights.sum(-1, keepdim=True)).half()


def encode_text(forward, *args, **kwargs):
    with patch.object(F, "scaled_dot_product_attention", clip_attention):
        return forward(*args, **kwargs)


def load_pipeline(config):
    prepare_runtime()
    from tianyi.models.sd21_textual_inversion import load_pipeline as load_sd21

    torch.set_num_threads(4)
    pipe = load_sd21(config, device="cpu").to("mlu:0")
    use_centered_group_norm(pipe.unet)
    use_centered_group_norm(pipe.vae)
    pipe.text_encoder.forward = partial(encode_text, pipe.text_encoder.forward)
    return pipe


def run(model, description):
    run_pipeline(
        model,
        description,
        loader=load_pipeline,
        generate_image_fn=generate_from_first_draw,
    )
