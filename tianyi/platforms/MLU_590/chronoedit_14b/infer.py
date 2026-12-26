"""Edit a source image with ChronoEdit 14B on MLU590."""

from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.a100_noise import normal_noise
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def prepare(pipe):
    # Apply the component dtypes before Accelerate installs its offload hooks.
    pipe.transformer.to(dtype=torch.bfloat16)
    pipe.image_encoder.to(dtype=torch.float32)
    pipe.vae.to(dtype=torch.bfloat16)


def edit(pipe, request, sampling):
    from diffusers.pipelines.chronoedit import pipeline_chronoedit

    from tianyi.models.chronoedit import edit_frame

    randn = pipeline_chronoedit.randn_tensor

    def draw(*args, **kwargs):
        # Keep the generator state used by the pipeline after its initial draw.
        native = randn(*args, **kwargs)
        noise, _ = normal_noise(request["seed"], native.numel())
        return torch.from_numpy(noise).reshape(native.shape).to(native)

    with patch.object(pipeline_chronoedit, "randn_tensor", draw):
        edit_frame(pipe, request, sampling, input_size=(768, 512), device="mlu:0")


if __name__ == "__main__":
    prepare_runtime()
    from tianyi.models.chronoedit import load_pipeline

    run_cli(
        partial(load_pipeline, device="mlu:0", prepare=prepare),
        edit,
        Path(__file__).resolve().parents[3] / "models/chronoedit_14b/config.json",
        __doc__,
    )
