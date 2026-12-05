"""Animate a reference image with the Wan 2.2 Scat I2V adapters."""

from pathlib import Path

import torch
from diffusers import UniPCMultistepScheduler, WanImageToVideoPipeline
from huggingface_hub import snapshot_download

from tianyi.models.video_diffusion import run_cli


def load_pipeline(config):
    torch.set_num_threads(4)
    base = snapshot_download(**config["checkpoint"])
    adapters = snapshot_download(**config["adapters"])
    pipe = WanImageToVideoPipeline.from_pretrained(
        base, torch_dtype=torch.bfloat16, local_files_only=True
    )
    pipe.scheduler = UniPCMultistepScheduler.from_config(
        pipe.scheduler.config, flow_shift=config["flow_shift"]
    )
    pipe.load_lora_weights(adapters, weight_name=config["high"], adapter_name="high")
    pipe.load_lora_weights(
        adapters,
        weight_name=config["low"],
        adapter_name="low",
        load_into_transformer_2=True,
    )
    pipe.transformer.set_adapters("high", 1.0)
    pipe.transformer_2.set_adapters("low", 1.0)
    return pipe


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        image_conditioned=True,
    )
