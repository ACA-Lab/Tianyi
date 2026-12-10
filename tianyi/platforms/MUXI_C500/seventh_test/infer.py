"""Generate images with 7th Test on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.seventh_test.infer", run_name="__main__")
