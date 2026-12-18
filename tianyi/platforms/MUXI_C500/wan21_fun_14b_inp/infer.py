"""Animate a first frame with Wan2.1-Fun-14B-InP on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.wan21_fun_14b_inp.infer", run_name="__main__")
