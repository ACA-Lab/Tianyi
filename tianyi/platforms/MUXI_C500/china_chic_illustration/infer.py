"""Generate images with China Chic Illustration on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.china_chic_illustration.infer", run_name="__main__")
