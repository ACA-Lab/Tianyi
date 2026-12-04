"""Generate video with the ModelScope Motion Consistency Model adapter."""

from pathlib import Path

import torch
from diffusers import LCMScheduler, TextToVideoSDPipeline
from huggingface_hub import snapshot_download
from peft import PeftModel

from tianyi.models.video_diffusion import run_cli


def load_pipeline(config):
    base = snapshot_download(**config["checkpoint"])
    adapter = Path(snapshot_download(**config["adapter"])) / "modelscopet2v-laion"
    pipe = TextToVideoSDPipeline.from_pretrained(
        base,
        torch_dtype=torch.float16,
        variant="fp16",
        local_files_only=True,
    )
    pipe.scheduler = LCMScheduler.from_pretrained(
        base,
        subfolder="scheduler",
        timestep_scaling=config["timestep_scaling"],
        local_files_only=True,
    )
    unet = PeftModel.from_pretrained(
        pipe.unet,
        str(adapter),
        adapter_name="pretrained_lora",
        torch_device="cpu",
        local_files_only=True,
    )
    pipe.unet = unet.merge_and_unload()
    pipe.enable_vae_slicing()
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"))
