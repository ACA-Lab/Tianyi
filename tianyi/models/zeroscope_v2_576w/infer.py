"""Generate video with Zeroscope v2 576w."""

from pathlib import Path

import numpy as np
from diffusers import DPMSolverMultistepScheduler, TextToVideoSDPipeline
from PIL import Image

from tianyi.models.diffusers_video_checkpoint import load_pipeline
from tianyi.models.video_diffusion import run_cli, write_video


def load_zeroscope(config):
    pipe = load_pipeline(config, pipeline_class=TextToVideoSDPipeline)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    return pipe


def write_frames(frames, output, fps):
    images = (
        Image.fromarray((frame.astype(np.float32) * 255).round().astype(np.uint8))
        for frame in frames
    )
    write_video(images, output, fps)


if __name__ == "__main__":
    run_cli(load_zeroscope, Path(__file__).with_name("config.json"), write_frames)
