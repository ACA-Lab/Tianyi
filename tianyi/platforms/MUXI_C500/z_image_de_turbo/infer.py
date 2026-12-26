"""Generate images with Z-Image De-Turbo on MetaX C500."""

import sys
from runpy import run_module

if __name__ == "__main__":
    sys.modules["flash_attn"] = None
    run_module("tianyi.models.z_image_de_turbo.infer", run_name="__main__")
