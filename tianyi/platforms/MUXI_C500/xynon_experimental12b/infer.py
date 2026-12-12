"""Generate images with Xynon Experimental12b on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.xynon_experimental12b.infer", run_name="__main__")
