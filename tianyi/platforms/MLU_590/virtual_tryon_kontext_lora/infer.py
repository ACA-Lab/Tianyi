"""Apply the virtual try-on Kontext adapter on MLU590."""

import sys
from pathlib import Path

import torch

from tianyi.models.image_to_image import run_cli
from tianyi.models.kontext_dev.model import apply_lora, load_base
from tianyi.platforms.MLU_590.precision import set_precision


def load_pipeline(config):
    pipe = load_base()
    lora = config["lora"]
    apply_lora(pipe, lora)
    pipe.set_adapters([lora["adapter_name"]], adapter_weights=[1.0])
    pipe.fuse_lora()
    pipe.to("mlu:0")
    return pipe, config["prompt_prefix"]


if __name__ == "__main__":
    for backend in ("transformer_engine", "xformers", "deepspeed"):
        sys.modules[backend] = None
    set_precision()
    torch.set_num_threads(4)
    from tianyi.models.virtual_tryon_kontext_lora.infer import edit

    config = (
        Path(__file__).resolve().parents[3]
        / "models/virtual_tryon_kontext_lora/config.json"
    )
    run_cli(load_pipeline, edit, config, __doc__)
