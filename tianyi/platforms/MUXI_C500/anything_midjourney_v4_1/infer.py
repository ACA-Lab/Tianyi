"""Generate images with Anything Midjourney v4.1 on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.anything_midjourney_v4_1.infer", run_name="__main__")
