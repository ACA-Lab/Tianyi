"""Generate video with SHINE SHUTTLE's AnimateDiff motion LoRA."""

import math
from pathlib import Path

import torch
from diffusers import (
    AnimateDiffPipeline,
    DDIMScheduler,
    MotionAdapter,
    StableDiffusionPipeline,
)
from diffusers.models.embeddings import SinusoidalPositionalEmbedding
from diffusers.utils import export_to_video
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors.torch import load_file

from tianyi.models.modelscope_files import download_files
from tianyi.models.video_diffusion import run_cli


def adapter_key(key):
    projection, direction, _ = key.rsplit(".", 2)
    projection = projection.removesuffix("_lora").replace(".processor.", ".")
    projection = projection.replace(".temporal_transformer.", ".")
    projection = projection.replace(".attention_blocks.0.", ".attn1.")
    projection = projection.replace(".attention_blocks.1.", ".attn2.")
    suffix = {"down": "lora_A", "up": "lora_B"}[direction]
    return f"unet.{projection}.{suffix}.weight"


def extend_positions(unet, num_frames):
    for module in unet.modules():
        if not isinstance(module, SinusoidalPositionalEmbedding):
            continue
        original = module.pe
        length, width = original.shape[1:]
        positions = torch.arange(length, num_frames, dtype=torch.float32).unsqueeze(1)
        frequencies = torch.exp(
            torch.arange(0, width, 2, dtype=torch.float32)
            * (-math.log(10000.0) / width)
        )
        phase = positions * frequencies
        extension = torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(1)
        # Keep the stored prefix, which includes the checkpoint's source rounding.
        module.pe = torch.cat((original, extension.unsqueeze(0).to(original)), dim=1)


def load_pipeline(config):
    torch.set_num_threads(8)
    torch.manual_seed(0)
    base = StableDiffusionPipeline.from_single_file(
        hf_hub_download(**config["base"]),
        config=str(download_files(**config["pipeline_config"])),
        local_files_only=True,
        torch_dtype=torch.float32,
        safety_checker=None,
        feature_extractor=None,
    )
    motion = MotionAdapter.from_pretrained(
        snapshot_download(**config["motion"]), torch_dtype=torch.float32
    )
    scheduler = DDIMScheduler.from_config(base.scheduler.config, **config["scheduler"])
    pipe = AnimateDiffPipeline(
        vae=base.vae,
        text_encoder=base.text_encoder,
        tokenizer=base.tokenizer,
        unet=base.unet,
        motion_adapter=motion,
        scheduler=scheduler,
    )
    weights = load_file(hf_hub_download(**config["adapter"]))
    pipe.load_lora_weights(
        {adapter_key(key): tensor for key, tensor in weights.items()},
        adapter_name="shine",
        low_cpu_mem_usage=False,
    )
    pipe.set_adapters("shine", config["adapter_scale"])
    extend_positions(pipe.unet, config["sampling"]["num_frames"])
    pipe.vae.enable_slicing()
    pipe.vae.enable_tiling()
    return pipe


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        save_video=export_to_video,
    )
