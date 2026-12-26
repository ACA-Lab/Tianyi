"""Run the PhysX voxel conversation on MLU590."""

from functools import partial

import torch

from tianyi.models import physx
from tianyi.platforms.MLU_590.precision import set_precision


def rotary_embedding(layer, x, position_ids):
    # The inner dimension is one. Multiplication preserves FP32 position values.
    angles = layer.inv_freq.float() * position_ids.unsqueeze(-1).float()
    angles = torch.cat((angles, angles), dim=-1)
    return (
        (angles.cos() * layer.attention_scaling).to(x.dtype),
        (angles.sin() * layer.attention_scaling).to(x.dtype),
    )


def load_vlm(checkpoint, processor):
    set_precision()
    torch.mlu.manual_seed_all(42)
    model, processor = physx.load_vlm(
        checkpoint, processor, device_map=None, use_fast=False
    )
    model.to("mlu:0")
    rotary = model.model.rotary_emb
    rotary.forward = partial(rotary_embedding, rotary)
    return model, processor
