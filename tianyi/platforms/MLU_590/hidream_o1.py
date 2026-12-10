"""Run HiDream O1 text-to-image checkpoints with MLU590 attention."""

import sys

from tianyi.platforms.MLU_590.precision import set_precision


def run_bf16(config, description):
    for backend in (
        "apex",
        "deepspeed",
        "flash_attn",
        "flash_attn_interface",
        "transformer_engine",
        "xformers",
    ):
        sys.modules[backend] = None

    from tianyi.models.hidream_o1 import run

    set_precision()
    run(config, description, device="mlu:0")
