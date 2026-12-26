"""Animate a still image with Cosmos Predict2 2B on MLU590."""

import sys
from pathlib import Path

from tianyi.platforms.MLU_590.precision import set_precision


def place_pipeline(pipe):
    pipe.enable_model_cpu_offload(device="mlu:0")


if __name__ == "__main__":
    sys.modules["transformer_engine"] = None
    set_precision()

    from diffusers import Cosmos2VideoToWorldPipeline

    from tianyi.models.cosmos_predict2_video import run_cli

    run_cli(
        Cosmos2VideoToWorldPipeline,
        place_pipeline,
        Path(__file__).with_name("config.json"),
        __doc__,
    )
