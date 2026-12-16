"""Load the native FP16 FLUX.1-dev LoRA runtime on MLU590."""

import sys

import torch
from diffusers.utils import import_utils

from tianyi.platforms.MLU_590.precision import set_precision


def load_pipeline(config, *, cpu_offload, convert_lora=None, num_threads=8):
    # Keep the default FLUX attention processor and skip optional FlashAttention imports.
    import_utils._flash_attn_available = False
    import_utils._flash_attn_3_available = False

    # Transformers otherwise replaces its T5 normalization with Apex on this image.
    sys.modules["apex.normalization"] = None

    from tianyi.models.flux_lora_fp16 import load_pipeline as load_flux

    torch.set_num_threads(num_threads)
    set_precision()
    return load_flux(
        {**config, "cpu_offload": cpu_offload},
        device="mlu:0",
        convert_lora=convert_lora,
    )
