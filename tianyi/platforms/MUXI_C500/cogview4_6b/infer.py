"""Generate images with CogView4 6B on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.cogview4_6b.infer", run_name="__main__")
