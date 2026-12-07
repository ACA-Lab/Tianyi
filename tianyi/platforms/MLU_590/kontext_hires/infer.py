"""Edit a reference image with Kontext HiRes on MLU590."""

from functools import partial
from pathlib import Path

import peft.tuners.lora.model as lora_model
import torch

from tianyi.models.image_to_image import run_cli
from tianyi.models.kontext_dev.model import apply_lora, edit, load_base
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/kontext_hires/config.json"


def load_pipeline(config):
    torch.set_num_threads(4)
    set_precision()
    lora_model.is_bnb_available = lambda: False
    lora_model.is_bnb_4bit_available = lambda: False
    pipe = load_base()
    position_embedding = pipe.transformer.pos_embed
    forward = position_embedding.forward

    def position_on_cpu(ids):
        if ids.device.type != "mlu":
            return forward(ids)
        cosine, sine = forward(ids.float().cpu())
        return cosine.to(ids.device), sine.to(ids.device)

    position_embedding.forward = position_on_cpu
    pipe.enable_model_cpu_offload(device="mlu:0")
    apply_lora(pipe, config["lora"])
    return pipe, ""


if __name__ == "__main__":
    run_cli(load_pipeline, partial(edit, generator_device="mlu:0"), CONFIG, __doc__)
