"""Generate an image with the FLUX Turbo Alpha LoRA on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.flux_turbo_alpha.infer", run_name="__main__")
