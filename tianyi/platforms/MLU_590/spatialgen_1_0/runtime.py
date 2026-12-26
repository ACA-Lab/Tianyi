"""Use the same random stream for SpatialGen's two rounds of denoising."""

import torch
from diffusers.models.attention_processor import (
    Attention,
    AttnProcessor2_0,
    XFormersAttnProcessor,
)
from diffusers.schedulers import scheduling_dpmsolver_multistep
from diffusers.utils.torch_utils import randn_tensor

from tianyi.platforms.MLU_590.a100_noise import normal_noise


def convert_attention(model, state):
    names = {"query": "to_q", "key": "to_k", "value": "to_v", "proj_attn": "to_out.0"}
    for path, layer in model.named_modules():
        if not getattr(layer, "_from_deprecated_attn_block", False):
            continue
        for old, new in names.items():
            for name in ("weight", "bias"):
                key = f"{path}.{old}.{name}"
                if key in state:
                    state[f"{path}.{new}.{name}"] = state.pop(key)


def set_attention(layer, use_memory_efficient_attention_xformers, attention_op=None):
    # Diffusers checks for CUDA before it reaches Cambricon's xFormers build.
    if use_memory_efficient_attention_xformers:
        layer.set_processor(XFormersAttnProcessor(attention_op=attention_op))
    else:
        layer.set_processor(AttnProcessor2_0())


def configure():
    from diffusers_spatialgen.pipelines import pipeline_sd

    offsets = {}

    def draw(shape, *, generator, **kwargs):
        native = randn_tensor(shape, generator=generator, **kwargs)
        values, offsets[generator] = normal_noise(
            generator.initial_seed(), native.numel(), offsets.get(generator, 0)
        )
        return torch.from_numpy(values).view_as(native).to(native)

    Attention.set_use_memory_efficient_attention_xformers = set_attention
    pipeline_sd.randn_tensor = draw
    scheduling_dpmsolver_multistep.randn_tensor = draw
