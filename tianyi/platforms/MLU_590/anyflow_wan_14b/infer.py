"""Generate videos with AnyFlow Wan 14B on MLU590."""

from pathlib import Path

import torch
from diffusers.utils import export_to_video
from far.models import transformer_far_wan_model as wan
from far.pipelines.pipeline_wan_anyflow import WanAnyFlowPipeline
from far.schedulers.scheduling_flowmap_euler_discrete import FlowMapDiscreteScheduler
from torch.nn import functional as F

from tianyi.models.anyflow_video import load_components
from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.MLU_590.anyflow_wan_13b.infer import (
    cpu_positions,
    cpu_rotary,
    cpu_step,
    cpu_timesteps,
    install_timestep_projection,
    native_attention,
)
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/anyflow_wan_14b/config.json"


def chunked_attention(
    query,
    key,
    value,
    attn_mask=None,
    dropout_p=0.0,
    is_causal=False,
    *,
    scale=None,
    enable_gqa=False,
):
    if (
        query.device.type != "mlu"
        or query.shape[-2] <= 512
        or attn_mask is not None
        or dropout_p
        or is_causal
        or enable_gqa
    ):
        return native_attention(
            query,
            key,
            value,
            attn_mask,
            dropout_p,
            is_causal,
            scale=scale,
            enable_gqa=enable_gqa,
        )
    # Split queries to limit memory while retaining the full key/value sequence.
    return torch.cat(
        [
            native_attention(block, key, value, scale=scale)
            for block in query.split(512, dim=-2)
        ],
        dim=-2,
    )


def load_pipeline(config):
    torch.set_num_threads(4)
    set_precision()
    wan.WanRotaryPosEmbed.forward = cpu_positions
    wan.apply_rotary_emb = cpu_rotary
    FlowMapDiscreteScheduler.set_timesteps = cpu_timesteps
    FlowMapDiscreteScheduler.step = cpu_step
    F.scaled_dot_product_attention = chunked_attention

    pipe = load_components(config, WanAnyFlowPipeline)
    install_timestep_projection(pipe.transformer)
    pipe.vae.enable_tiling()
    return pipe


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        CONFIG,
        save_video=export_to_video,
        placement_override="resident",
        resident_device="mlu:0",
    )
