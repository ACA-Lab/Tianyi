"""Run SDXL 1.0 Inpainting on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.sdxl_inpainting_0_1.infer", run_name="__main__")
