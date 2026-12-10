"""Generate images with ChenkinNoob XL v0.2 on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.chenkinnoob_xl_v0_2.infer", run_name="__main__")
