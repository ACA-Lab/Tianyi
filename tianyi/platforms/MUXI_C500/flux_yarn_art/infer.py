"""Generate images with FLUX Yarn Art LoRA on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.flux_yarn_art.infer", run_name="__main__")
