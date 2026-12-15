"""Generate a camera-controlled DreamX video on MetaX C500."""

import diffusers
import transformers

from tianyi.models.dreamx_world_5b_cam.infer import main

if __name__ == "__main__":
    # Keep MACA FlashAttention in DreamX and skip the Triton rotary imports in the loaders.
    diffusers.utils.import_utils._flash_attn_available = False
    transformers.utils.import_utils.is_flash_attn_2_available = lambda: False
    transformers.utils.is_flash_attn_2_available = lambda: False
    main()
