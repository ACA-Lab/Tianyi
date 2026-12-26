"""Generate video with Wan2.1 LongCat step 1000 on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.wan21_longcat_step1000.infer", run_name="__main__")
