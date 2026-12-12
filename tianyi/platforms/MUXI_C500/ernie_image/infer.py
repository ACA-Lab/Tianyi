"""Generate images with ERNIE Image on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.ernie_image.infer", run_name="__main__")
