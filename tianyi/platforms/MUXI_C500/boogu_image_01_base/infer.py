"""Generate images with Boogu Image 0.1 Base on MetaX C500."""

import os
from runpy import run_module

from diffusers.utils import import_utils as diffusers_imports
from transformers import utils
from transformers.utils import import_utils

from tianyi.platforms.MUXI_C500.boogu_image_01_turbo.infer import swiglu


def main():
    # Keep Boogu's native attention while skipping unavailable NVIDIA callbacks.
    os.environ["device"] = "cuda:0"
    diffusers_imports._flash_attn_available = False
    utils.is_flash_attn_2_available = import_utils.is_flash_attn_2_available = (
        lambda: False
    )
    from boogu.models.transformers import block_lumina2

    block_lumina2.swiglu = swiglu
    run_module("tianyi.models.boogu_image_01_base.infer", run_name="__main__")


if __name__ == "__main__":
    main()
