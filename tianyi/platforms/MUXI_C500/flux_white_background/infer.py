"""Generate images with FLUX White Background LoRA on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.flux_white_background.infer", run_name="__main__")
