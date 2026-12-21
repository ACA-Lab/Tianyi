"""Run Joyfox Upscale2K on a MetaX C500."""

from pathlib import Path

import peft.tuners.lora.model as lora
import torch
from diffusers import QwenImageEditPipeline

from tianyi.models.image_to_image import run_cli
from tianyi.models.joyfox_qwen_edit_2511_upscale_2k import infer
from tianyi.models.kontext_dev.model import apply_lora


def load_pipeline(config):
    base = config["base"]
    pipe = QwenImageEditPipeline.from_pretrained(
        base["repo_id"], revision=base["revision"], torch_dtype=torch.bfloat16
    )
    apply_lora(pipe, config["lora"])
    pipe.enable_sequential_cpu_offload()
    return pipe


if __name__ == "__main__":
    lora.is_bnb_available = lambda: False
    lora.is_bnb_4bit_available = lambda: False
    run_cli(
        load_pipeline,
        infer.edit,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
