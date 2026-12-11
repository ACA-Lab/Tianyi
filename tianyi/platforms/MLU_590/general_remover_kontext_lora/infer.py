"""Remove an object from an image with FLUX.1 Kontext on MLU590."""

import sys
from functools import partial
from pathlib import Path

import torch

from tianyi.models.image_to_image import run_cli
from tianyi.models.kontext_dev.model import apply_lora, edit, load_base
from tianyi.platforms.MLU_590.precision import set_precision


def load_pipeline(config):
    pipe = load_base()
    apply_lora(pipe, config["lora"])
    pipe.to("mlu:0")
    embedding = pipe.transformer.pos_embed
    native_forward = embedding.forward

    def position_on_cpu(ids):
        # Keep the original FP64 rotary calculation and transfer the FP32 tables.
        return tuple(table.to(ids.device) for table in native_forward(ids.cpu()))

    embedding.forward = position_on_cpu
    return pipe, config["prompt_prefix"]


if __name__ == "__main__":
    for backend in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None
    set_precision()
    torch.set_num_threads(4)
    config = (
        Path(__file__).resolve().parents[3]
        / "models/general_remover_kontext_lora/config.json"
    )
    run_cli(
        load_pipeline,
        partial(edit, prepare_image=None, generator_device="mlu:0"),
        config,
        __doc__,
    )
