"""Generate video with Zeroscope v2 576w."""

from pathlib import Path

from diffusers import DPMSolverMultistepScheduler, TextToVideoSDPipeline

from tianyi.models.diffusers_video_checkpoint import load_pipeline
from tianyi.models.video_diffusion import run_cli


def load_zeroscope(config):
    pipe = load_pipeline(config, pipeline_class=TextToVideoSDPipeline)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    return pipe


if __name__ == "__main__":
    run_cli(load_zeroscope, Path(__file__).with_name("config.json"))
