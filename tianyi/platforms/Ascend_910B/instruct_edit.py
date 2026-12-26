"""Run InstructPix2Pix on Ascend 910B."""

from functools import partial
from importlib import import_module
from itertools import count
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F

from tianyi.models.image_to_image import run_cli
from tianyi.models.instruct_edit import edit, load_pipeline
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import normal_block

native_attention = F.scaled_dot_product_attention


def bounded_attention(
    query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, **kwargs
):
    if (
        query.size(-2) <= 32768
        or key.size(-2) <= 128
        or attn_mask is not None
        or dropout_p
        or is_causal
    ):
        return native_attention(
            query, key, value, attn_mask, dropout_p, is_causal, **kwargs
        )

    # Split query rows to bound NPU memory while retaining all keys and values.
    limit = 2048 if query.size(-1) > 256 else 8192
    return torch.cat(
        [
            native_attention(part.contiguous(), key, value, **kwargs)
            for part in query.split(limit, dim=-2)
        ],
        dim=-2,
    )


def philox_edit(pipe, request, sampling, **options):
    offsets = count()

    def draw(shape, *, generator, device, dtype):
        values = normal_block(generator.initial_seed(), shape, next(offsets))
        return torch.from_numpy(values).to(device=device, dtype=dtype)

    pipeline = import_module(type(pipe).__module__)
    scheduler = import_module(type(pipe.scheduler).__module__)
    with (
        patch.object(pipeline, "randn_tensor", draw),
        patch.object(scheduler, "randn_tensor", draw),
    ):
        edit(pipe, request, sampling, **options)


def main(name, *, philox=False, **options):
    use_fp32()
    config = Path(__file__).resolve().parents[2] / "models" / name / "config.json"
    with patch.object(F, "scaled_dot_product_attention", bounded_attention):
        run_cli(
            partial(load_pipeline, device="npu:0"),
            partial(philox_edit if philox else edit, **options),
            config,
            __doc__,
        )
