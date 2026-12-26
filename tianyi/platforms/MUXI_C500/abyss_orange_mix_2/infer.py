"""Generate images with AbyssOrangeMix2 on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.abyss_orange_mix_2.infer", run_name="__main__")
