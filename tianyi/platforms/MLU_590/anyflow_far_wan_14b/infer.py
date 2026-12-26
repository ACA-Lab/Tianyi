"""Generate video in frame blocks with AnyFlow FAR Wan 14B on MLU590."""

from functools import partial
from pathlib import Path

import torch
from accelerate import hooks
from diffusers.utils import export_to_video
from far.models import transformer_far_wan_model as wan
from far.pipelines.pipeline_far_wan_anyflow import FARWanAnyFlowPipeline
from far.schedulers.scheduling_flowmap_euler_discrete import FlowMapDiscreteScheduler
from torch.nn import functional as F

from tianyi.models.anyflow_video import load_components
from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.MLU_590.anyflow_far_wan_13b.infer import (
    attention,
    attention_blocks,
    causal_mask,
)
from tianyi.platforms.MLU_590.anyflow_wan_13b.infer import (
    cpu_positions,
    cpu_rotary,
    cpu_step,
    cpu_timesteps,
    install_timestep_projection,
)
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/anyflow_far_wan_14b/config.json"


class HostPositions:
    """Keep complex128 phases on CPU when Accelerate moves block inputs."""

    def __init__(self, phases):
        self.phases = phases

    def __getitem__(self, name):
        return self.phases[name]

    def __setitem__(self, name, value):
        self.phases[name] = value


def positions(embedder, far_cfg, device, clean_hidden_states=None, is_causal=True):
    return HostPositions(
        cpu_positions(embedder, far_cfg, device, clean_hidden_states, is_causal)
    )


@torch.inference_mode(False)
@torch.no_grad()
def frame_mask(model, far_cfg, clean_hidden_states, device, dtype):
    return causal_mask(model, far_cfg, clean_hidden_states, device, dtype)


def load_pipeline(config):
    torch.set_num_threads(8)
    set_precision()
    wan.WanRotaryPosEmbed.forward = positions
    wan.apply_rotary_emb = cpu_rotary
    FlowMapDiscreteScheduler.set_timesteps = cpu_timesteps
    FlowMapDiscreteScheduler.step = cpu_step
    wan.FAR_Wan_Transformer3DModel._build_causal_mask = frame_mask
    wan.create_block_mask = lambda mask_mod, **kwargs: mask_mod
    wan.flex_attention = lambda q, k, v, block_mask: attention_blocks(
        q, k, v, mask_fn=block_mask, block_size=512
    )
    F.scaled_dot_product_attention = partial(attention, block_size=512)
    hooks.set_module_tensor_to_device = partial(
        hooks.set_module_tensor_to_device, clear_cache=False
    )
    pipe = load_components(config, FARWanAnyFlowPipeline)
    install_timestep_projection(pipe.transformer)
    pipe.vae.enable_tiling()
    return pipe


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        CONFIG,
        offload_device="mlu",
        generator_device="mlu",
        save_video=export_to_video,
    )
