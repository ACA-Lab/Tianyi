"""Generate images with the FFusion DreamShaper XL LoRA on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    sys.modules.update(deepspeed=None, xformers=None, transformer_engine=None)
    from tianyi.models.ffusion_xl_dreamshaper_lora import infer
    from tianyi.models.text_to_image import run_cli

    set_precision()
    run_cli(
        partial(infer.load_pipeline, device="mlu:0"),
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
