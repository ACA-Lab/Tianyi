"""Generate images with MergeStove 2.5D on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.mergestove_2_5d.infer", run_name="__main__")
