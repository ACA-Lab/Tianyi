"""Generate images with the four-step Flash SD3 adapter on MLU590."""

import sys
from pathlib import Path

import torch
import torch_mlu  # noqa: F401

from tianyi.models.modelscope_files import download_files
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    for backend in (
        "deepspeed",
        "xformers",
        "transformer_engine",
        "bitsandbytes",
        "apex",
    ):
        sys.modules[backend] = None

    from diffusers import SD3Transformer2DModel, StableDiffusion3Pipeline
    from diffusers.schedulers.scheduling_flash_flow_match_euler_discrete import (
        FlashFlowMatchEulerDiscreteScheduler,
    )
    from huggingface_hub import snapshot_download
    from peft import PeftModel

    torch.set_num_threads(4)
    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True

    base = download_files(**config["base"])
    options = {"torch_dtype": torch.float16, "local_files_only": True}
    transformer = SD3Transformer2DModel.from_pretrained(
        base, subfolder="transformer", **options
    )
    transformer = PeftModel.from_pretrained(
        transformer, snapshot_download(**config["adapter"]), local_files_only=True
    )
    pipe = StableDiffusion3Pipeline.from_pretrained(
        base, transformer=transformer, text_encoder_3=None, tokenizer_3=None, **options
    )
    pipe.scheduler = FlashFlowMatchEulerDiscreteScheduler.from_pretrained(
        base, subfolder="scheduler", local_files_only=True
    )
    return pipe.to("mlu:0")


if __name__ == "__main__":
    config = Path(__file__).resolve().parents[3] / "models/flash_sd3/config.json"
    run_cli(
        load_pipeline,
        config,
        __doc__,
        sampling_overrides={"generator_device": "mlu:0"},
    )
