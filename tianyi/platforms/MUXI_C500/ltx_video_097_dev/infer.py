"""Generate two-stage LTX-Video 0.9.7 Dev clips on MetaX C500."""

from runpy import run_module

from diffusers.utils import import_utils as diffusers_imports
from transformers import utils
from transformers.utils import import_utils

if __name__ == "__main__":
    # The optional FlashAttention extension in MACA lacks the Triton kernels.
    import_utils.is_flash_attn_2_available = lambda: False
    utils.is_flash_attn_2_available = import_utils.is_flash_attn_2_available
    diffusers_imports.is_flash_attn_available = lambda: False

    run_module("tianyi.models.ltx_video_097_dev.infer", run_name="__main__")
