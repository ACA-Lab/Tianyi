"""Generate images with Diffusion Fashion on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.diffusion_fashion.infer", run_name="__main__")
