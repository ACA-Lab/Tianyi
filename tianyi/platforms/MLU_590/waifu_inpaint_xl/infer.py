"""Edit the full input canvas with Waifu-Inpaint-XL on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    for backend in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None
    from tianyi.models.waifu_inpaint_xl import infer

    set_precision()
    run_cli(
        partial(infer.load_pipeline, device="mlu:0"),
        partial(infer.edit_full_frame, generator_device="mlu:0"),
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
