"""Generate portraits with Shakker AWPortrait-QW on MLU590."""

import sys
from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision
from tianyi.platforms.MLU_590.qwen_image_rope import cache_frequencies, install


def load_pipeline(config):
    from tianyi.models.shakker_awportrait_qw import infer

    pipe = infer.load_pipeline(config, device="mlu:0")
    cache_frequencies(pipe.transformer.pos_embed)
    return pipe


def main():
    for backend in ("bitsandbytes", "deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None

    import peft.tuners.lora.model as lora
    from diffusers.models.transformers import transformer_qwenimage

    from tianyi.models.shakker_awportrait_qw import infer

    lora.is_bnb_available = lora.is_bnb_4bit_available = lambda: False
    set_precision()
    install(transformer_qwenimage)
    run_cli(
        load_pipeline,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
        sampling_overrides={"generator_device": "mlu:0"},
    )


if __name__ == "__main__":
    main()
