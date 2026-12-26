"""Generate images with Fluently XL Final on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.fluently_xl_final.infer", run_name="__main__")
