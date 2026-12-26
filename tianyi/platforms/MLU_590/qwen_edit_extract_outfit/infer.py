"""Extract a flat clothing mockup with Qwen Edit 2511 on MLU590."""

import sys
from pathlib import Path

import torch

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision
from tianyi.platforms.MLU_590.qwen_image_rope import cache_frequencies, install


def load_pipeline(config):
    from tianyi.models.qwen_edit_extract_outfit import infer

    pipe = infer.load_pipeline(config, device="mlu:0")
    cache_frequencies(pipe.transformer.pos_embed)
    return pipe


@torch.inference_mode()
def main():
    for backend in ("bitsandbytes", "deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None

    import peft.tuners.lora.model as lora
    from diffusers.models.transformers import transformer_qwenimage

    from tianyi.models.qwen_edit_extract_outfit import infer

    lora.is_bnb_available = lora.is_bnb_4bit_available = lambda: False
    set_precision()
    torch.set_num_threads(8)
    install(transformer_qwenimage)
    run_cli(
        load_pipeline,
        infer.edit,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )


if __name__ == "__main__":
    main()
