"""Generate an image with the Jovie MJ5 FLUX LoRA on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.jovie_flux_mj5.infer", run_name="__main__")
