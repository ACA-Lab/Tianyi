"""Apply a texture with Qwen Image Edit 2509 on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.qwen_image_rope import install
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def main():
    sys.modules["bitsandbytes"] = None
    prepare_runtime()
    from diffusers.models.transformers import transformer_qwenimage

    from tianyi.models.qwen_edit_apply_texture import infer

    install(transformer_qwenimage)
    run_cli(
        partial(infer.load_single, offload_device="mlu:0", cpu_threads=8),
        partial(infer.edit_rgb, image_list=True),
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )


if __name__ == "__main__":
    main()
