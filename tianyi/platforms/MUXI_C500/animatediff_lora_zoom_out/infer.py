"""Generate video with AnimateDiff Motion LoRA Zoom Out on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.animatediff_lora_zoom_out.infer", run_name="__main__")
