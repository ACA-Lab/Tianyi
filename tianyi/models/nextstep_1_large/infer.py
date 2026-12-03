"""Generate images with StepFun's NextStep-1-Large pipeline."""

from pathlib import Path

import torch

from tianyi.models.nextstep import load_pipeline
from tianyi.models.text_to_image import run_cli


@torch.inference_mode()
def generate_image(pipe, prompt, *, seed, hw, **sampling):
    return pipe.generate_image(prompt, seed=seed, hw=tuple(hw), **sampling)[0]


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        __doc__,
        generate=generate_image,
    )
