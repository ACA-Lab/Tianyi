"""Generate images with SemiRealMix on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.semi_real_mix.infer", run_name="__main__")
