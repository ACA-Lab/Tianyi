"""Generate images with PRXPixel T2I on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.prxpixel_t2i.infer", run_name="__main__")
