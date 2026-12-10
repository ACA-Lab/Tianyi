"""Generate images with the fal FLUX.2-dev Turbo LoRA on MLU590."""

from functools import partial
from pathlib import Path

import torch
import torch_mlu  # noqa: F401

from tianyi.models.fal_flux2_dev_turbo.infer import load_pipeline
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.flux2_klein import use_cpu_positions


@torch.no_grad()
def prepare_pipeline(pipe):
    for component in (pipe.text_encoder, pipe.transformer, pipe.vae):
        for parameter in component.parameters():
            parameter.data = parameter.data.clone()


def main():
    use_cpu_positions()
    config = (
        Path(__file__).resolve().parents[3] / "models/fal_flux2_dev_turbo/config.json"
    )
    run_cli(
        partial(load_pipeline, offload_device="mlu", prepare_pipeline=prepare_pipeline),
        config,
        __doc__,
    )


if __name__ == "__main__":
    main()
