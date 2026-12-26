"""Generate videos with AnyFlow Wan 1.3B on MLU590."""

from functools import wraps
from pathlib import Path

import diffusers
import torch
from diffusers.models.embeddings import Timesteps
from far.models import transformer_far_wan_model as wan
from far.pipelines.pipeline_wan_anyflow import WanAnyFlowPipeline
from far.schedulers.scheduling_flowmap_euler_discrete import FlowMapDiscreteScheduler
from huggingface_hub import snapshot_download
from torch.nn import functional as F

from tianyi.models.video_diffusion import run_cli, write_truncated_video
from tianyi.platforms.MLU_590.precision import set_precision

native_positions = wan.WanRotaryPosEmbed.forward
native_rotary = wan.apply_rotary_emb
native_timesteps = FlowMapDiscreteScheduler.set_timesteps
native_step = FlowMapDiscreteScheduler.step
native_attention = F.scaled_dot_product_attention


def cpu_positions(embedder, far_cfg, device, clean_hidden_states=None, is_causal=True):
    return native_positions(embedder, far_cfg, "cpu", clean_hidden_states, is_causal)


def cpu_rotary(states, frequencies):
    return native_rotary(states.cpu(), frequencies).to(states.device)


def cpu_timesteps(scheduler, num_inference_steps=None, device=None):
    return native_timesteps(scheduler, num_inference_steps, device="cpu")


def cpu_step(
    scheduler,
    model_output,
    timestep=None,
    sample=None,
    r_timestep=None,
    return_dict=True,
):
    output = native_step(
        scheduler,
        model_output.cpu(),
        timestep,
        sample.cpu(),
        r_timestep,
        return_dict=return_dict,
    )
    if return_dict:
        return type(output)(prev_sample=output.prev_sample.to(model_output.device))
    return (output[0].to(model_output.device),)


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
        or min(query.shape[-2], key.shape[-2]) <= 4096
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

    # Each block still attends to the full key/value sequence.
    return torch.cat(
        [
            native_attention(block, key, value, scale=scale)
            for block in query.split(4096, dim=-2)
        ],
        dim=-2,
    )


def install_timestep_projection(transformer):
    for module in transformer.modules():
        if isinstance(module, Timesteps):
            original = module.forward

            @wraps(original)
            def project(timesteps, forward=original):
                return forward(timesteps.cpu()).to("mlu:0")

            module.forward = project


def load_pipeline(config):
    diffusers.AnyFlowTransformer3DModel = wan.FAR_Wan_Transformer3DModel
    diffusers.FlowMapEulerDiscreteScheduler = FlowMapDiscreteScheduler
    wan.WanRotaryPosEmbed.forward = cpu_positions
    wan.apply_rotary_emb = cpu_rotary
    FlowMapDiscreteScheduler.set_timesteps = cpu_timesteps
    FlowMapDiscreteScheduler.step = cpu_step
    F.scaled_dot_product_attention = chunked_attention

    checkpoint = snapshot_download(**config["checkpoint"])
    pipe = WanAnyFlowPipeline.from_pretrained(checkpoint, local_files_only=True)
    install_timestep_projection(pipe.transformer)
    return pipe.to(dtype=torch.bfloat16)


def main():
    torch.set_num_threads(4)
    set_precision()
    config = Path(__file__).resolve().parents[3] / "models/anyflow_wan_13b/config.json"
    run_cli(
        load_pipeline,
        config,
        save_video=write_truncated_video,
        resident_device="mlu:0",
        generator_device="mlu:0",
    )


if __name__ == "__main__":
    main()
