"""Generate images with the RouWei 0.8 ComfyUI workflow on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.rouwei_08.infer", run_name="__main__")
