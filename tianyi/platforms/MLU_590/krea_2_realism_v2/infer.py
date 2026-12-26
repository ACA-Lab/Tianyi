"""Generate images with Krea 2 Realism V2 on MLU590."""

import sys
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download

from tianyi.models.lokr import merge_lokr
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.krea2_turbo_pipeline import (
    download_turbo_directory,
    keep_rotary_on_cpu,
)
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/krea_2_realism_v2/config.json"


def load_pipeline(config):
    from diffusers import Krea2Pipeline

    from tianyi.models.krea2_native import parameter_name

    torch.set_num_threads(4)
    set_precision()
    base = download_turbo_directory(config["base"])
    pipe = Krea2Pipeline.from_pretrained(
        base, torch_dtype=torch.bfloat16, local_files_only=True
    )
    merge_lokr(
        pipe.transformer,
        hf_hub_download(**config["adapter"]),
        parameter_name,
        scale=config["adapter_scale"],
    )
    keep_rotary_on_cpu(pipe.transformer)
    return pipe.to("mlu:0")


if __name__ == "__main__":
    for package in ("transformer_engine", "xformers"):
        sys.modules[package] = None
    run_cli(load_pipeline, CONFIG, __doc__)
