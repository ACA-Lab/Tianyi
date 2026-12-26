"""Generate an image with Aurora ONE FP16 on MLU590."""

import sys
from functools import partial
from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    sys.modules.update(deepspeed=None, xformers=None, transformer_engine=None)
    from tianyi.models.stable_diffusion import load_sd15_single_file

    set_precision()
    load_pipeline = partial(load_sd15_single_file, device="mlu:0", upcast_vae=False)
    config = Path(__file__).resolve().parents[3] / "models/aurora_one/config.json"
    run_cli(load_pipeline, config, __doc__)
