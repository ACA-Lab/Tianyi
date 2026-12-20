"""Run Qwen-Image-Edit-2509 with sequential offload on MLU590."""

from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime

if __name__ == "__main__":
    prepare_runtime()
    import peft.tuners.lora.model as lora

    from tianyi.models.qwen_image_edit_2509 import infer

    lora.is_bnb_available = lora.is_bnb_4bit_available = lambda: False
    config = Path(infer.__file__).with_name("config.json")
    run_cli(infer.load_pipeline, infer.edit, config, __doc__)
