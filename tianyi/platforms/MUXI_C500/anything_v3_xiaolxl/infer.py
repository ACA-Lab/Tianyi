"""Generate images with the xiaolxl Anything V3.0 checkpoint on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.anything_v3_xiaolxl.infer", run_name="__main__")
