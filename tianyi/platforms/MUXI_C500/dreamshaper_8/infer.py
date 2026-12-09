"""Generate images with DreamShaper 8 on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.dreamshaper_8.infer", run_name="__main__")
