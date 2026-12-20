"""Run AnimeScreencap on MLU590."""

from copy import deepcopy
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from tianyi.models.text_to_image import generate_image, run_cli
from tianyi.platforms.MLU_590 import clip_fp16
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime

from . import conditioning, spatial


def encode(encoder, input_ids, attention_mask=None):
    result = encoder(input_ids.cpu())
    return result.last_hidden_state.to(input_ids.device), result.pooler_output.to(
        input_ids.device
    )


def load(config):
    prepare_runtime()
    from tianyi.models.sd21_textual_inversion import load_pipeline

    torch.set_num_threads(4)
    pipe = load_pipeline(config, device="cpu")
    encoder = deepcopy(pipe.text_encoder)
    clip_fp16.prepare(encoder)
    pipe.text_encoder.forward = partial(encode, encoder)
    pipe.to("mlu:0")
    conditioning.install(pipe.unet)
    spatial.install(pipe)
    return pipe


def attention(native, query, key, value, *args, **kwargs):
    if key.size(-2) != 77 or query.size(-2) not in (64, 256, 1024, 4096):
        return native(query, key, value, *args, **kwargs)
    # Cross-attention rounds weights to FP16 for the product only.
    logits = (query.float() @ key.float().transpose(-1, -2)) * 0.125
    weights = (logits - logits.amax(-1, keepdim=True)).exp()
    total = weights.half().float() @ value.float()
    return (total / weights.sum(-1, keepdim=True)).half()


def generate(pipe, prompt, **kwargs):
    cross_attention = partial(attention, F.scaled_dot_product_attention)
    with patch.object(F, "scaled_dot_product_attention", cross_attention):
        return generate_image(pipe, prompt, **kwargs)


if __name__ == "__main__":
    config = Path(__file__).resolve().parents[3] / "models/anime_screencap/config.json"
    run_cli(load, config, __doc__, generate=generate)
