"""Edit videos with Kiwi-Edit 5B on MetaX C500."""

import os


def main():
    from diffusers.utils import import_utils as diffusers_imports
    from transformers import utils as transformers_utils
    from transformers.utils import import_utils as transformers_imports

    # The published pipeline uses SDPA and the TorchVision video reader.
    diffusers_imports._flash_attn_available = False
    transformers_utils.is_flash_attn_2_available = (
        transformers_imports.is_flash_attn_2_available
    ) = lambda: False
    os.environ["FORCE_QWENVL_VIDEO_READER"] = "torchvision"

    from tianyi.models.kiwi_edit_5b.infer import main as infer

    infer()


if __name__ == "__main__":
    main()
