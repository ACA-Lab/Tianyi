"""Generate images with ResAdapter v1 SDXL on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.resadapter_v1_sdxl.infer", run_name="__main__")
