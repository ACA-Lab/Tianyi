"""Generate images with MagicalMix v2 on MLU590."""

from pathlib import Path

import torch_mlu  # noqa: F401

from tianyi.models.stable_diffusion import load_sd15_single_file
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    return load_sd15_single_file(
        {**config, "scheduler": {}}, device="mlu:0", upcast_vae=False
    )


if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_cli(
        load_pipeline,
        models / "magical_mix_v2/config.json",
        __doc__,
        sampling_overrides={
            "num_inference_steps": 50,
            "guidance_scale": 7.5,
            "generator_device": "cpu",
        },
    )
