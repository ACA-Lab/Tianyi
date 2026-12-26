"""Generate images with SD 1.5 DALLE-2 on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.sd15_dalle2.infer", run_name="__main__")
