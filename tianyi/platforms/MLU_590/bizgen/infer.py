"""Run BizGen on MLU590."""

from pathlib import Path

import torch_mlu  # noqa: F401
from diffusers import EulerDiscreteScheduler

from tianyi.models.bizgen.infer import load_pipeline as load_bizgen
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    pipe = load_bizgen(config, device="mlu:0")
    pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)
    return pipe


if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run_cli(load_pipeline, models / "bizgen" / "config.json", __doc__)
