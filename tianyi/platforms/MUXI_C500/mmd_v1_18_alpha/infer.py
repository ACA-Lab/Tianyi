"""Generate images with MMD V1-18 Model Merge Alpha on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.mmd_v1_18_alpha.infer", run_name="__main__")
