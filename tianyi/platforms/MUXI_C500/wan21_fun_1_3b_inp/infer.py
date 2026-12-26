"""Generate Wan2.1 Fun 1.3B InP clips from text on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.wan21_fun_1_3b_inp.infer", run_name="__main__")
