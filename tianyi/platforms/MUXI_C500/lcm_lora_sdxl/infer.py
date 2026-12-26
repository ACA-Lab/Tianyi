"""Edit a source image with LCM-LoRA for SDXL on MetaX C500."""

from functools import partial
from pathlib import Path

import torch
from diffusers.utils import import_utils as diffusers_imports
from transformers import utils as transformers_utils
from transformers.utils import import_utils as transformers_imports

from tianyi.models.image_to_image import run_cli


def flash_attention_available():
    return False


def main():
    # Use the native attention route from the C500 precision run.
    diffusers_imports._flash_attn_available = False
    transformers_utils.is_flash_attn_2_available = flash_attention_available
    transformers_imports.is_flash_attn_2_available = flash_attention_available
    from tianyi.models.lcm_lora_sdxl import infer

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    run_cli(
        infer.load_pipeline,
        partial(infer.edit, size=1024),
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )


if __name__ == "__main__":
    main()
