"""Run Watermark Remover with FLUX.1 Kontext on MetaX C500."""

from runpy import run_module

import peft.tuners.lora.model as lora
from torch.nn import functional as F

from tianyi.platforms.MUXI_C500.kontext_attention import chunked_attention

if __name__ == "__main__":
    lora.is_bnb_available = lambda: False
    lora.is_bnb_4bit_available = lambda: False
    F.scaled_dot_product_attention = chunked_attention
    run_module(
        "tianyi.models.watermark_remover_kontext_lora.infer", run_name="__main__"
    )
