"""Replace a character with the appearance shown in the reference image."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def main():
    for backend in ("bitsandbytes", "deepspeed", "transformer_engine", "xformers"):
        sys.modules[backend] = None

    from tianyi.models.qwen_edit_lora import EDIT_2511, edit_rgb_pair, load_single

    from .offload import batch_transfers

    def edit(pipe, request, sampling):
        with batch_transfers(pipe.transformer):
            edit_rgb_pair(pipe, request, sampling, size=(512, 512))

    set_precision()
    config = (
        Path(__file__).resolve().parents[3]
        / "models/qwen_monochrome_charachange/config.json"
    )
    run_cli(
        partial(load_single, base=EDIT_2511, offload_device="mlu:0"),
        edit,
        config,
        __doc__,
        image_count=2,
    )


if __name__ == "__main__":
    main()
