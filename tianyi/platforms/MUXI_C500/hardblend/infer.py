"""Generate images with HARDblend on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.hardblend.infer", run_name="__main__")
