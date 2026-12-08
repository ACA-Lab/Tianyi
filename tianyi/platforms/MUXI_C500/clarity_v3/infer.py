"""Generate images with Clarity v3 on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.clarity_v3.infer", run_name="__main__", alter_sys=True)
