"""Generate an image from a Krea 2 style reference on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.krea2_style_reference.infer", run_name="__main__")
