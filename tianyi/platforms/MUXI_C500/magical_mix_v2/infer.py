"""Generate images with MagicalMix v2 on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.magical_mix_v2.infer", run_name="__main__")
