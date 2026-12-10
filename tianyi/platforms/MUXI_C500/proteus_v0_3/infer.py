"""Generate images with Proteus v0.3 on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.proteus_v0_3.infer", run_name="__main__")
