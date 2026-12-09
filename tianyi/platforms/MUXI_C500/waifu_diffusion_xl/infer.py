"""Generate images with Waifu Diffusion XL Aesthetic 0.9 on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.waifu_diffusion_xl.infer", run_name="__main__")
