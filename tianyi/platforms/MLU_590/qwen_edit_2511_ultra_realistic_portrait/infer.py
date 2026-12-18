"""Edit portraits with Qwen Image Edit 2511 and the URP_20 LoRA on MLU590."""

from pathlib import Path

import torch

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.qwen_image_edit_2511.infer import split_vae_bias
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


@torch.inference_mode()
def main():
    prepare_runtime()
    import peft.tuners.lora.model as lora

    from tianyi.models.qwen_edit_2511_ultra_realistic_portrait import infer

    lora.is_bnb_available = lora.is_bnb_4bit_available = lambda: False

    def load_pipeline(config):
        pipe = infer.load_pipeline(config, offload_device="mlu:0")
        split_vae_bias(pipe.vae)
        return pipe

    config = Path(infer.__file__).with_name("config.json")
    run_cli(load_pipeline, infer.edit, config, __doc__)


if __name__ == "__main__":
    main()
