"""Generate images with ReV Animated v1.2.2 on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.rev_animated_v122.infer", run_name="__main__")
