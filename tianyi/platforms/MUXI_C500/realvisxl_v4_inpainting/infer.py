"""Run RealVisXL V4.0 Inpainting on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.realvisxl_v4_inpainting.infer", run_name="__main__")
