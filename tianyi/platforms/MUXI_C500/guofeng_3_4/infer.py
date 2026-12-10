"""Generate images with GuoFeng 3.4 on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.guofeng_3_4.infer", run_name="__main__")
