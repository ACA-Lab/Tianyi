"""Generate images with Fluently XL v4 on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.fluently_xl_v4.infer", run_name="__main__")
