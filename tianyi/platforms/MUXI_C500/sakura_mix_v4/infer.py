"""Generate images with SakuraMix v4 on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.sakura_mix_v4.infer", run_name="__main__")
