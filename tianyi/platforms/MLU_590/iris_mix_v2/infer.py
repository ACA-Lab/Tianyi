"""Generate images with IrisMix v2 on MLU590."""

import sys

from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    sys.modules.update(deepspeed=None, xformers=None, transformer_engine=None)
    from torch.nn import functional

    from tianyi.models.iris_mix_v2.infer import main
    from tianyi.platforms.MLU_590.wan_sdpa import query_chunked_sdpa

    set_precision()
    attention = functional.scaled_dot_product_attention
    functional.scaled_dot_product_attention = query_chunked_sdpa
    try:
        main(device="mlu:0")
    finally:
        functional.scaled_dot_product_attention = attention
