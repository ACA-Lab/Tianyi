"""Generate images with FLUX Fusion DS v0 FP8 on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.flux_fusion_ds_v0_fp8.infer", run_name="__main__")
