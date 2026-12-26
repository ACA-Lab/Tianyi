"""Run the four-step SDXL-Lightning UNet on a CUDA GPU."""

from pathlib import Path

import torch
from diffusers import (
    EulerDiscreteScheduler,
    StableDiffusionXLPipeline,
    UNet2DConditionModel,
)
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors.torch import load_file

from tianyi.models.text_to_image import run_cli


def load_pipeline(config, device="cuda:0"):
    base = snapshot_download(**config["base"])
    weights = hf_hub_download(**config["checkpoint"])
    unet_config = UNet2DConditionModel.load_config(
        base, subfolder="unet", local_files_only=True
    )
    unet = UNet2DConditionModel.from_config(unet_config).to(device, torch.float16)
    unet.load_state_dict(
        load_file(
            weights, device="cpu" if str(device).startswith("npu") else str(device)
        ),
        strict=True,
    )
    pipe = StableDiffusionXLPipeline.from_pretrained(
        base, unet=unet, torch_dtype=torch.float16, local_files_only=True
    ).to(device)
    pipe.scheduler = EulerDiscreteScheduler.from_config(
        pipe.scheduler.config, timestep_spacing="trailing"
    )
    return pipe


def main():
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)


if __name__ == "__main__":
    main()
