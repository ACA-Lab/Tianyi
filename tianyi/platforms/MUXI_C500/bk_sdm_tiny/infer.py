"""Generate images with BK-SDM Tiny on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.bk_sdm_tiny.infer", run_name="__main__")
