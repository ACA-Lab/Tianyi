"""Run Anything-Preservation on MLU590."""

from pathlib import Path

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision


def load_pipeline(config):
    from diffusers import DPMSolverMultistepScheduler

    from tianyi.models.stable_diffusion import load_pipeline as load_sd

    set_precision()
    pipe = load_sd(config, device="mlu:0")
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    return pipe


if __name__ == "__main__":
    config = (
        Path(__file__).resolve().parents[3] / "models/anything_preservation/config.json"
    )
    run_cli(
        load_pipeline, config, __doc__, sampling_overrides={"generator_device": "mlu:0"}
    )
