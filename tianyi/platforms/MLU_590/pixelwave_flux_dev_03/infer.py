"""Run PixelWave FLUX.1-dev 03 on MLU590."""

from pathlib import Path

import torch_mlu  # noqa: F401

from tianyi.models.flux_checkpoint import load_pipeline
from tianyi.models.text_to_image import run_cli


def load_mlu_pipeline(config):
    return load_pipeline(
        {**config, "dtype": "float16", "cpu_offload": False}, device="mlu:0"
    )


if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_cli(
        load_mlu_pipeline,
        models / "pixelwave_flux_dev_03" / "config.json",
        __doc__,
        sampling_overrides={"num_inference_steps": 28},
    )
