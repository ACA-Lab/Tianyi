"""Edit source images with Instruction-Tuning SD Cartoonizer on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

MODEL = Path(__file__).resolve().parents[3] / "models" / "instruct_cartoonizer"

if __name__ == "__main__":
    for backend in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None
    from tianyi.models.instruct_edit import edit, load_pipeline

    set_precision()
    run_cli(
        partial(load_pipeline, device="mlu:0"),
        partial(edit, size=(512, 512), device="mlu:0"),
        MODEL / "config.json",
        __doc__,
    )
