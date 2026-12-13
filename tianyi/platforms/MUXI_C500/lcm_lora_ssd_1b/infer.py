"""Edit an image with LCM-LoRA for SSD-1B on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module(
        "tianyi.models.lcm_lora_ssd_1b.infer", run_name="__main__", alter_sys=True
    )
