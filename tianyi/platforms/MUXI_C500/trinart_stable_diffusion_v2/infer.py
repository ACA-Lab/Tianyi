"""Generate images with Trinart Stable Diffusion v2 on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.trinart_stable_diffusion_v2.infer", run_name="__main__")
