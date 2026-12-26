"""Run MergeStove 2.5D on MLU590."""

import sys

from torch.nn import functional

from tianyi.platforms.MLU_590.precision import set_precision
from tianyi.platforms.MLU_590.wan_sdpa import query_chunked_sdpa

if __name__ == "__main__":
    sys.modules.update(deepspeed=None, xformers=None, transformer_engine=None)
    from tianyi.models.mergestove_2_5d.infer import main

    set_precision()
    original = functional.scaled_dot_product_attention
    functional.scaled_dot_product_attention = query_chunked_sdpa
    try:
        main(device="mlu:0")
    finally:
        functional.scaled_dot_product_attention = original
