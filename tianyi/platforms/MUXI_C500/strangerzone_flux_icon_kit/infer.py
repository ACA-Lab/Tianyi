"""Generate an image with the FLUX Icon Kit LoRA on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.strangerzone_flux_icon_kit.infer", run_name="__main__")
