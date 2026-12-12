"""Generate images with the SD3.5 Linear Red Light LoRA on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.sd35_linear_red_light.infer", run_name="__main__")
