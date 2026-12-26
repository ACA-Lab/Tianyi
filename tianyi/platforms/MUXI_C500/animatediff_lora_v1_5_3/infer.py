"""Generate video with AnimateDiff Motion LoRA v1.5.3 on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.animatediff_lora_v1_5_3.infer", run_name="__main__")
