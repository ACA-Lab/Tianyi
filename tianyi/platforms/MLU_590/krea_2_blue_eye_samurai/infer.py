"""Generate with the Blue Eye Samurai adapter on MLU590."""

import sys
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.krea2_turbo_pipeline import download_turbo_directory
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/krea_2_blue_eye_samurai/config.json"
)


def load_pipeline(config):
    from diffusers import DiffusionPipeline

    torch.set_num_threads(8)
    set_precision()
    pipe = DiffusionPipeline.from_pretrained(
        download_turbo_directory(config["base"]),
        custom_pipeline="/opt/tianyi/krea2-edit/outfit/pipeline.py",
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        trust_remote_code=True,
    )
    pipe.load_lora_weights(hf_hub_download(**config["adapter"]))
    return pipe.to("mlu:0")


if __name__ == "__main__":
    for package in ("transformer_engine", "xformers"):
        sys.modules[package] = None
    run_cli(load_pipeline, CONFIG, __doc__)
