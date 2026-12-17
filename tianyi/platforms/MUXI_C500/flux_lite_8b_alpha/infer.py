"""Generate images with FLUX.1 Lite 8B Alpha on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.flux_lite_8b_alpha.infer", run_name="__main__")
