"""Generate images with LonganMix on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.longan_mix.infer", run_name="__main__")
