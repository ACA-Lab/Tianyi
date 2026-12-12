"""Generate images with Anything v4.0 on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.anything_v4.infer", run_name="__main__")
