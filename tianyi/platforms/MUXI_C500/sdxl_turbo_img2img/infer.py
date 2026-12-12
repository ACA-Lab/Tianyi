"""Run SDXL-Turbo image-to-image on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.sdxl_turbo_img2img.infer", run_name="__main__")
