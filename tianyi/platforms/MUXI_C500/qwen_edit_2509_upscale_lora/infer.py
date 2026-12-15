"""Run Qwen Edit 2509 Upscale LoRA on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.qwen_edit_2509_upscale_lora.infer", run_name="__main__")
