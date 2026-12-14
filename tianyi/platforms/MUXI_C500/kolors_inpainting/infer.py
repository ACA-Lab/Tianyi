"""Inpaint a predicted background with Kolors on MetaX C500."""

from pathlib import Path

import torch
from diffusers.utils import import_utils as diffusers_imports
from transformers import utils
from transformers.utils import import_utils

from tianyi.models.image_to_image import run_cli


def main():
    # Kolors uses sliced attention. Skip the NVIDIA FlashAttention imports on C500.
    diffusers_imports._flash_attn_available = False
    utils.is_flash_attn_2_available = import_utils.is_flash_attn_2_available = (
        lambda: False
    )
    from tianyi.models.kolors_inpainting import infer

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    run_cli(
        infer.load_pipeline,
        infer.edit,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )


if __name__ == "__main__":
    main()
