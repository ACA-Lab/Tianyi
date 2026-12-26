"""Generate images with Stable Diffusion v1.4 on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.sd_v1_4_original.infer", run_name="__main__")
