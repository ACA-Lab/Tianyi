"""Generate images with the FLUX String Sandal LoRA on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.openfree_flux_string_sandal.infer", run_name="__main__")
