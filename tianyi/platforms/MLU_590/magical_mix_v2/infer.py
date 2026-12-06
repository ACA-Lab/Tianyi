"""Generate images with the MagicalMix v2 Softer preset on MLU590."""

import torch_mlu  # noqa: F401
from torch.nn import functional

from tianyi.models.magical_mix_v2.infer import main
from tianyi.platforms.MLU_590.wan_sdpa import query_chunked_sdpa

if __name__ == "__main__":
    original_sdpa = functional.scaled_dot_product_attention
    functional.scaled_dot_product_attention = query_chunked_sdpa
    try:
        main(device="mlu:0")
    finally:
        functional.scaled_dot_product_attention = original_sdpa
