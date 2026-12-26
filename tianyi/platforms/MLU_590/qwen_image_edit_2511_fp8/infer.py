"""Edit a photograph with the 1038lab Qwen Image Edit 2511 FP8 weights on MLU590."""

from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def main():
    prepare_runtime()
    import peft.tuners.lora.model as lora
    import torch

    from tianyi.models.qwen_image_edit_2511_fp8 import infer

    lora.is_bnb_available = lora.is_bnb_4bit_available = lambda: False
    torch.set_num_threads(8)
    run_cli(
        partial(infer.load_pipeline, device="mlu:0"),
        infer.edit,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )


if __name__ == "__main__":
    main()
