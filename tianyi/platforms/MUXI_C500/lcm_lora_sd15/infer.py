"""Edit an image with SD1.5 LCM-LoRA on MetaX C500."""

from functools import partial
from pathlib import Path

from diffusers.utils import import_utils as diffusers_imports
from transformers import utils as transformers_utils
from transformers.utils import import_utils as transformers_imports

from tianyi.models.image_to_image import run_cli


def main():
    # Diffusers uses native SDPA for this pipeline on C500.
    diffusers_imports._flash_attn_available = False
    transformers_utils.is_flash_attn_2_available = (
        transformers_imports.is_flash_attn_2_available
    ) = lambda: False

    from tianyi.models.lcm_lora_sd15 import infer

    run_cli(
        infer.load_pipeline,
        partial(infer.edit, size=512),
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )


if __name__ == "__main__":
    main()
