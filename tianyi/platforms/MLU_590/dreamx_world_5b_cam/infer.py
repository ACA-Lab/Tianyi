"""Generate camera-controlled DreamX video on MLU590."""

from tianyi.models.dreamx_world_5b_cam.infer import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()

    from diffusers.utils import import_utils

    # DreamX calls FlashAttention directly. Avoid the optional CUDA extension.
    import_utils._xformers_available = False
    from models import attention_utils

    if (
        not attention_utils.FLASH_ATTN_2_AVAILABLE
        or attention_utils.FLASH_ATTN_3_AVAILABLE
    ):
        raise RuntimeError("DreamX requires Cambricon FlashAttention 2")
    main(device="mlu:0")
