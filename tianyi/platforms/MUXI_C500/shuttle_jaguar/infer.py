"""Generate images with Shuttle Jaguar on three MetaX C500 cards."""

import sys
from runpy import run_module

if __name__ == "__main__":
    # The MACA FlashAttention extension lacks the backward operator Diffusers imports.
    sys.modules["flash_attn"] = None
    run_module("tianyi.models.shuttle_jaguar.infer", run_name="__main__")
