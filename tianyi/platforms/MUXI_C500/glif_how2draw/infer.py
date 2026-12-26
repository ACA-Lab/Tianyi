"""Generate an image with the FLUX How2Draw LoRA on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.glif_how2draw.infer", run_name="__main__")
