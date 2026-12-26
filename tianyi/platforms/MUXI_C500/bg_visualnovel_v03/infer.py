"""Generate images with BG Visual Novel v0.3 on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.bg_visualnovel_v03.infer", run_name="__main__")
