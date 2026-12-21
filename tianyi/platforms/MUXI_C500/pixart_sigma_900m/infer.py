"""Generate images with PixArt-Sigma 900M on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.pixart_sigma_900m.infer", run_name="__main__")
