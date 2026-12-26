"""Relight a source photograph using the grayscale map of a second capture."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def main():
    for backend in ("bitsandbytes", "deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None

    from tianyi.models.qwen_edit_lora import edit_rgb_pair, load_single
    from tianyi.platforms.MLU_590.qwen_monochrome_charachange.offload import (
        batch_transfers,
    )

    def edit(pipe, request, sampling):
        with batch_transfers(pipe.transformer):
            edit_rgb_pair(pipe, request, sampling)

    set_precision()
    config = (
        Path(__file__).resolve().parents[3]
        / "models/qwen_multi_angle_lighting/config.json"
    )
    run_cli(
        partial(load_single, offload_device="mlu:0"),
        edit,
        config,
        __doc__,
        image_count=2,
    )


if __name__ == "__main__":
    main()
