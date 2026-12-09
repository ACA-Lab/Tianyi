"""Generate images with Marvel What If Diffusion on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.marvel_what_if_diffusion.infer", run_name="__main__")
