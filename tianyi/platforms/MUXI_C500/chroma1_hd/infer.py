"""Generate images with Chroma1 HD on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.chroma1_hd.infer", run_name="__main__")
