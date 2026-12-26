"""Generate images with Ranma Diffusion on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.ranma_diffusion.infer", run_name="__main__")
