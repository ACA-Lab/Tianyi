"""Generate images with TensorArt SD3.5 Large TurboX on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.sd35_large_turbox.infer", run_name="__main__")
