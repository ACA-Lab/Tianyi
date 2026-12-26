"""Run Sakana AI's EvoSDXL-JP v1 on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    sys.modules.update(deepspeed=None, xformers=None, transformer_engine=None)
    import torch

    from tianyi.models.evo_sdxl_jp.infer import load_pipeline

    torch.set_num_threads(4)
    set_precision()
    run_cli(
        partial(load_pipeline, device="mlu:0"),
        Path(__file__).resolve().parents[3] / "models/evo_sdxl_jp/config.json",
        __doc__,
    )
