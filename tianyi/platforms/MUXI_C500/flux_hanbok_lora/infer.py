"""Generate an image with the Hanbok FLUX LoRA on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.flux_hanbok_lora.infer", run_name="__main__")
