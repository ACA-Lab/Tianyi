"""Generate images with Stable Diffusion 3.5 Small Preview 1 on MLU590."""

import sys
from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime

CONFIG = Path(__file__).resolve().parents[3] / "models/sd35_small_preview1/config.json"


def load_pipeline(config):
    prepare_runtime()
    # The fused Apex norm returns FP32 to an FP16 T5 projection.
    sys.modules["apex.normalization"] = None

    from tianyi.models.sd35_small_preview1.infer import load_pipeline as load_sd35

    return load_sd35(config, device="mlu:0")


if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG, __doc__)
