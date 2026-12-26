"""Generate images with Magic Wan Image V2 on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.magic_wan_image_v2.infer", run_name="__main__")
