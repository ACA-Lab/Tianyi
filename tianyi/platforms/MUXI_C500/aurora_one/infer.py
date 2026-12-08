"""Generate images with Aurora ONE FP16 on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.aurora_one.infer", run_name="__main__", alter_sys=True)
