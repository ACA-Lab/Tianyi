"""Generate images with Karlo v1 Alpha on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.karlo_v1_alpha.infer", run_name="__main__")
