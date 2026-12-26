"""Generate images with FLUX.1 Krea Dev on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.flux_1_krea_dev.infer", run_name="__main__")
