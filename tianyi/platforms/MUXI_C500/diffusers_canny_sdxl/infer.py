"""Generate an SDXL image from a Canny map and a caption on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.diffusers_canny_sdxl.infer", run_name="__main__")
