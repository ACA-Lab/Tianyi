"""Run Valorant Diffusion on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    sys.modules.update(deepspeed=None, xformers=None, transformer_engine=None)
    from tianyi.models.stable_diffusion import load_pipeline

    set_precision()
    run_cli(
        partial(load_pipeline, device="mlu:0"),
        Path(__file__).resolve().parents[3] / "models/valorant_diffusion/config.json",
        __doc__,
    )
