"""Apply FireRed Image Edit 1.0 on MLU590."""

import sys
from functools import partial
from pathlib import Path

if __name__ == "__main__":
    for backend in ("deepspeed", "transformer_engine", "flash_attn", "xformers"):
        sys.modules[backend] = None

    from tianyi.models.firered_image_edit_1 import infer
    from tianyi.platforms.MLU_590.precision import set_precision

    set_precision()
    infer.run_cli(
        partial(infer.load_pipeline, offload_device="mlu:0"),
        infer.edit_rgb,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
