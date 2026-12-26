"""Transfer a reference material to a source photograph on MLU590."""

import sys
from pathlib import Path

import torch

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision
from tianyi.platforms.MLU_590.qwen_image_rope import cache_frequencies, install


def load(config):
    from tianyi.models.qwen_edit_lora import load_single

    pipe = load_single(config, cpu_threads=None, device="mlu:0")
    cache_frequencies(pipe.transformer.pos_embed)
    return pipe


@torch.inference_mode()
def main():
    for backend in ("bitsandbytes", "deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None

    from diffusers.models.transformers import transformer_qwenimage

    from tianyi.models.qwen_edit_lora import edit_rgb_pair

    set_precision()
    install(transformer_qwenimage)
    config = (
        Path(__file__).resolve().parents[3]
        / "models/qwen_2509_material_transfer/config.json"
    )
    run_cli(load, edit_rgb_pair, config, __doc__, image_count=2)


if __name__ == "__main__":
    main()
