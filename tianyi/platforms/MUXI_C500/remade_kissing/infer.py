"""Animate a reference image with Remade Kissing on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.remade_kissing.infer", run_name="__main__")
