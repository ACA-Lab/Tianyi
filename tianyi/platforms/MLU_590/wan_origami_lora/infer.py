"""Generate origami videos with the Wan2.1 14B LoRA on MLU590."""

import sys
from functools import partial
from pathlib import Path

import torch

from tianyi.models.video_diffusion import run_cli
from tianyi.platforms.MLU_590.precision import set_precision
from tianyi.platforms.MLU_590.video_patch import initial_noise, patch_embedding

CONFIG = Path(__file__).resolve().parents[3] / "models/wan_origami_lora/config.json"


def load_pipeline(config):
    from diffusers.schedulers.scheduling_unipc_multistep_wan21 import (
        UniPCMultistepScheduler,
    )
    from huggingface_hub import hf_hub_download

    from tianyi.models.wan_text_to_video import load_pipeline as load_wan

    pipe = load_wan(config)
    pipe.scheduler = UniPCMultistepScheduler.from_config(
        pipe.scheduler.config, flow_shift=config["flow_shift"]
    )
    pipe.to("mlu:0")
    adapter = Path(hf_hub_download(**config["adapter"]))
    pipe.load_lora_weights(str(adapter.parent), weight_name=adapter.name)
    layer = pipe.transformer.patch_embedding
    layer.forward = partial(patch_embedding, layer)
    return pipe


if __name__ == "__main__":
    set_precision()
    for package in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[package] = None

    from diffusers.pipelines.wan import pipeline_wan
    from diffusers.utils import export_to_video

    pipeline_wan.randn_tensor = initial_noise
    run_cli(
        load_pipeline,
        CONFIG,
        save_video=export_to_video,
        generator_device="mlu:0",
        offload_device="mlu:0",
        inference_context=torch.no_grad,
    )
