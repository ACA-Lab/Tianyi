"""Generate images with Tempest v0.1 on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.tempest_v0_1.infer", run_name="__main__")
