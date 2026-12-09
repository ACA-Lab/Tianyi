"""Generate images with Tencent SRPO on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.tencent_srpo.infer", run_name="__main__")
