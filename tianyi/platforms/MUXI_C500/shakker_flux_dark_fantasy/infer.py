"""Generate an image with the Shakker FLUX Dark Fantasy LoRA on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.shakker_flux_dark_fantasy.infer", run_name="__main__")
