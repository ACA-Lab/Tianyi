"""Run the official ImgEdit Judge with Cambricon FlashAttention."""

import os
from pathlib import Path

from tianyi.platforms.MLU_590.precision import set_precision

from ._judge import judge


def move_rotary_buffers(model):
    for module in model.modules():
        if "inv_freq" in module._non_persistent_buffers_set:
            module.inv_freq = module.inv_freq.to(model.device)
            if hasattr(module, "original_inv_freq"):
                module.original_inv_freq = module.inv_freq


if __name__ == "__main__":
    if os.environ.get("TIANYI_IMGEDIT_FAST") != "1":
        set_precision()
    judge(Path("/outputs"), prepare_model=move_rotary_buffers)
