"""Edit an image with Boogu Image 0.1 Edit on MetaX C500."""

import os
from runpy import run_module

import diffusers.utils


def configure_boogu():
    os.environ["device"] = "cuda:0"
    # MACA lacks the FlashAttention callbacks that Diffusers registers at import.
    diffusers.utils.is_flash_attn_available = lambda: False
    from boogu.models.transformers import block_lumina2

    # Boogu captures SwiGLU when constructing the feed-forward layers.
    block_lumina2.swiglu = block_lumina2.torch_swiglu


if __name__ == "__main__":
    configure_boogu()
    run_module("tianyi.models.boogu_image_01_edit.infer", run_name="__main__")
