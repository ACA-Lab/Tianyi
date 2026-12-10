"""Generate images with Arcane Diffusion on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.arcane_diffusion.infer", run_name="__main__")
