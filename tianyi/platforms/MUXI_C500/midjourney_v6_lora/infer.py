"""Generate images with Midjourney v6 LoRA on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.midjourney_v6_lora.infer", run_name="__main__")
