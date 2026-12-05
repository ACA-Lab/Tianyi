"""Run Furry Diffusion on MLU590."""

from functools import partial
from pathlib import Path

import torch_mlu  # noqa: F401

from tianyi.models.stable_diffusion import load_pipeline
from tianyi.models.text_to_image import generate_image, run_cli


def generate(pipe, prompt, **sampling):
    sampling["negative_prompt"] = None
    return generate_image(pipe, prompt, **sampling)


if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_cli(
        partial(load_pipeline, device="mlu:0", feature_extractor=None),
        models / "furry_diffusion/config.json",
        __doc__,
        generate=generate,
    )
