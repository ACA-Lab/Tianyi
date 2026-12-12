"""Generate images with FLUX.1 Dev scaled FP8 on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.flux_dev_scaled_fp8.infer", run_name="__main__")
