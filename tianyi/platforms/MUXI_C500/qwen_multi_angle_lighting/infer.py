"""Relight a photograph with Qwen Image Edit 2509 on MetaX C500."""

from pathlib import Path

from peft.tuners.lora import model as peft_lora

from tianyi.models.qwen_multi_angle_lighting import infer

if __name__ == "__main__":
    peft_lora.is_bnb_available = lambda: False
    peft_lora.is_bnb_4bit_available = lambda: False
    infer.run_cli(
        infer.load_single,
        infer.edit_rgb_pair,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
        image_count=2,
    )
