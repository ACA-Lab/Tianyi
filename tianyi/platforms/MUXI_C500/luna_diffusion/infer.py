"""Generate images with Luna Diffusion on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.luna_diffusion.infer", run_name="__main__")
