"""Run NVIDIA AnyFlow FAR Wan 1.3B on MLU590."""

from pathlib import Path

import torch
from far.models import transformer_far_wan_model as wan
from far.pipelines import pipeline_far_wan_anyflow as far
from far.schedulers.scheduling_flowmap_euler_discrete import FlowMapDiscreteScheduler
from torch.nn import functional as F

from tianyi.models.anyflow_video import load_components
from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.anyflow_wan_13b.infer import (
    cpu_positions,
    cpu_rotary,
    cpu_step,
    cpu_timesteps,
    install_timestep_projection,
    native_attention,
)
from tianyi.platforms.MLU_590.precision import set_precision

native_mask = wan.FAR_Wan_Transformer3DModel._build_causal_mask
native_noise = far.randn_tensor


def initial_noise(shape, *, generator, device, dtype):
    latents = native_noise(shape, generator=generator, device=device, dtype=dtype)
    noise, _ = normal_noise(generator.initial_seed(), latents.numel())
    return torch.from_numpy(noise).reshape_as(latents).to(latents.device)


def causal_mask(model, far_cfg, clean_hidden_states, device, dtype):
    return native_mask(model, far_cfg, clean_hidden_states, "cpu", dtype)


def attention_blocks(query, key, value, *, mask_fn=None, scale=None, block_size=4096):
    # Keep every key visible to each query block and apply FAR's frame mask.
    key, value = key.contiguous(), value.contiguous()
    blocks = []
    for start in range(0, query.size(-2), block_size):
        block = query[..., start : start + block_size, :].contiguous()
        mask = None
        if mask_fn is not None:
            rows = torch.arange(start, start + block.size(-2))[:, None]
            cols = torch.arange(key.size(-2))[None, :]
            mask = mask_fn(torch.tensor(0), torch.tensor(0), rows, cols).to(
                query.device
            )
        blocks.append(native_attention(block, key, value, attn_mask=mask, scale=scale))
    return torch.cat(blocks, dim=-2)


def attention(
    query,
    key,
    value,
    attn_mask=None,
    dropout_p=0.0,
    is_causal=False,
    *,
    scale=None,
    enable_gqa=False,
    block_size=4096,
):
    if (
        query.device.type == "mlu"
        and query.size(-2) > block_size
        and attn_mask is None
        and not (dropout_p or is_causal or enable_gqa)
    ):
        return attention_blocks(query, key, value, scale=scale, block_size=block_size)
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


def load_pipeline(config):
    wan.WanRotaryPosEmbed.forward = cpu_positions
    wan.apply_rotary_emb = cpu_rotary
    FlowMapDiscreteScheduler.set_timesteps = cpu_timesteps
    FlowMapDiscreteScheduler.step = cpu_step
    wan.FAR_Wan_Transformer3DModel._build_causal_mask = causal_mask
    wan.create_block_mask = lambda mask_mod, **kwargs: mask_mod
    wan.flex_attention = lambda q, k, v, block_mask: attention_blocks(
        q, k, v, mask_fn=block_mask
    )
    F.scaled_dot_product_attention = attention
    far.randn_tensor = initial_noise

    pipe = load_components(config, far.FARWanAnyFlowPipeline, vae_dtype=torch.float32)
    install_timestep_projection(pipe.transformer)
    return pipe.to("mlu:0")


def main():
    torch.set_num_threads(8)
    set_precision()
    config = (
        Path(__file__).resolve().parents[3] / "models/anyflow_far_wan_13b/config.json"
    )
    run_cli(load_pipeline, config, offload_device="mlu:0", generator_device="mlu:0")


if __name__ == "__main__":
    main()
