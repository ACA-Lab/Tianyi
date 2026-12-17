"""Run Qwen Edit Anything2Real Alpha on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def main():
    sys.modules["bitsandbytes"] = None
    sys.modules["transformer_engine"] = None
    from tianyi.models.qwen_edit_anything_to_real.infer import edit, load_pipeline

    set_precision()
    model = (
        Path(__file__).resolve().parents[3] / "models" / "qwen_edit_anything_to_real"
    )
    run_cli(
        partial(load_pipeline, device="mlu:0"),
        edit,
        model / "config.json",
        __doc__,
    )


if __name__ == "__main__":
    main()
