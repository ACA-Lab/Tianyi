"""Generate images with Jasper's four-step Flash SD3 adapter."""

from pathlib import Path

import torch
from diffusers import SD3Transformer2DModel, StableDiffusion3Pipeline
from diffusers.schedulers.scheduling_flash_flow_match_euler_discrete import (
    FlashFlowMatchEulerDiscreteScheduler,
)
from huggingface_hub import snapshot_download
from peft import PeftModel

from tianyi.models.modelscope_files import download_files
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    base = download_files(**config["base"])
    transformer = SD3Transformer2DModel.from_pretrained(
        base, subfolder="transformer", torch_dtype=torch.float16, local_files_only=True
    )
    transformer = PeftModel.from_pretrained(
        transformer, snapshot_download(**config["adapter"]), local_files_only=True
    )
    pipe = StableDiffusion3Pipeline.from_pretrained(
        base,
        transformer=transformer,
        torch_dtype=torch.float16,
        text_encoder_3=None,
        tokenizer_3=None,
        local_files_only=True,
    )
    pipe.scheduler = FlashFlowMatchEulerDiscreteScheduler.from_pretrained(
        base, subfolder="scheduler", local_files_only=True
    )
    return pipe.to("cuda")


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
