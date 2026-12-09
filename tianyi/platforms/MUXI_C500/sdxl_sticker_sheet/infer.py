"""Generate images with the SDXL StickerSheet LoRA on MetaX C500."""

from diffusers.utils import import_utils as diffusers_imports
from transformers import utils as transformers_utils
from transformers.utils import import_utils as transformers_imports


def flash_attention_available():
    return False


def main():
    # The validated FP16 runtime uses native PyTorch attention.
    diffusers_imports._flash_attn_available = False
    transformers_utils.is_flash_attn_2_available = flash_attention_available
    transformers_imports.is_flash_attn_2_available = flash_attention_available
    from tianyi.models.sdxl_sticker_sheet.infer import main as generate

    generate()


if __name__ == "__main__":
    main()
