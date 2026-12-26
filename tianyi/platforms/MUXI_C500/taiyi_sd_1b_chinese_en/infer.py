"""Generate images with Taiyi Stable Diffusion 1B Chinese-EN v0.1 on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.taiyi_sd_1b_chinese_en.infer", run_name="__main__")
