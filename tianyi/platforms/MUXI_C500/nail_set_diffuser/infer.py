"""Generate images with Nail Set Diffuser on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.nail_set_diffuser.infer", run_name="__main__")
