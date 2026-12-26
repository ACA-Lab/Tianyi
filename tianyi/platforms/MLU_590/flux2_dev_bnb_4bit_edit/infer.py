"""Edit an image with the prequantized FLUX.2 dev NF4 checkpoint on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli

MODEL = Path(__file__).resolve().parents[3] / "models/flux2_dev_bnb_4bit_edit"


def load_pipeline(config):
    import torch
    from diffusers import Flux2Pipeline

    from tianyi.platforms.MLU_590.bnb_nf4 import install
    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()
    install(double_quant=False)
    pipe = Flux2Pipeline.from_pretrained(
        config["repo_id"], revision=config["revision"], torch_dtype=torch.bfloat16
    )
    pos_embed = pipe.transformer.pos_embed
    original_forward = pos_embed.forward

    def forward(ids):
        if ids.device.type != "mlu":
            return original_forward(ids)
        cos, sin = original_forward(ids.cpu())
        return cos.to(ids.device), sin.to(ids.device)

    pos_embed.forward = forward
    pipe.enable_model_cpu_offload(device="mlu")
    return pipe


def main():
    sys.modules["transformer_engine"] = None

    from tianyi.models.qwen_edit_lora import edit_rgb

    run_cli(
        load_pipeline,
        partial(edit_rgb, image_list=True),
        MODEL / "config.json",
        __doc__,
    )


if __name__ == "__main__":
    main()
