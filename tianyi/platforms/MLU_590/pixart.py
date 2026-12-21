"""Run PixArt with mixed-precision T5 on MLU590."""

from functools import partial
from pathlib import Path

import torch_mlu  # noqa: F401
from diffusers import DPMSolverMultistepScheduler, PixArtSigmaPipeline

from tianyi.models.pixart import load_pipeline
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.t5 import use_weight_dtype_for_norms

MODELS = Path(__file__).resolve().parents[2] / "models"


def load_model(config, *, pipeline_class):
    pipe = load_pipeline(
        config,
        pipeline_class=pipeline_class,
        scheduler_class=DPMSolverMultistepScheduler,
        device="mlu:0",
        upcast_vae=pipeline_class is PixArtSigmaPipeline,
    )
    use_weight_dtype_for_norms(pipe.text_encoder)
    return pipe


def run(model, description, *, pipeline_class):
    run_cli(
        partial(load_model, pipeline_class=pipeline_class),
        MODELS / model / "config.json",
        description,
    )
