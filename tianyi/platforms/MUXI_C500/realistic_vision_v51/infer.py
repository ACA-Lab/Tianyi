"""Generate images with Realistic Vision v5.1 on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.realistic_vision_v51.infer", run_name="__main__")
