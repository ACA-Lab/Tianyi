"""Edit the full input canvas with Stable Diffusion 2 on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    for backend in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None
    from tianyi.models.sd2_inpainting import infer

    set_precision()
    run_cli(
        partial(infer.load_sd_inpaint_fp16, device="mlu:0"),
        partial(infer.edit_full_frame, generator_device="mlu:0"),
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
