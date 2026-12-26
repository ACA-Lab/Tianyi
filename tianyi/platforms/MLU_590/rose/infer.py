"""Remove masked objects and their effects from video on MLU590."""

import sys

import torch

from tianyi.platforms.MLU_590.precision import set_precision

DEVICE = "mlu:0"


def prepare_runtime():
    set_precision()
    sys.modules["transformer_engine"] = None
    sys.modules["deepspeed"] = None
    from diffusers.utils import import_utils

    # ROSE dispatches directly to native FlashAttention 2.
    import_utils._xformers_available = False
    import apex.normalization as apex_norm

    try:
        sys.modules["apex.normalization"] = None
        from transformers.models.t5 import modeling_t5
    finally:
        sys.modules["apex.normalization"] = apex_norm
    if modeling_t5.T5LayerNorm.__module__ != modeling_t5.__name__:
        raise RuntimeError("ROSE requires the original T5 RMSNorm implementation")

    from rose.models import wan_transformer3d

    if (
        wan_transformer3d.FLASH_ATTN_3_AVAILABLE
        or not wan_transformer3d.FLASH_ATTN_2_AVAILABLE
        or not torch._C._dispatch_has_kernel_for_dispatch_key(
            "flash_attn::_flash_attn_varlen_forward", "PrivateUse1"
        )
    ):
        raise RuntimeError(
            "ROSE requires the native MLU FlashAttention 2 varlen kernel"
        )


def main():
    prepare_runtime()
    from tianyi.models.rose.infer import main as infer

    infer(device=DEVICE)


if __name__ == "__main__":
    main()
