"""Generate video with VDO Animov 512x."""

from pathlib import Path

from diffusers import DDIMScheduler, TextToVideoSDPipeline

from tianyi.models.diffusers_video_checkpoint import load_pipeline as load_checkpoint
from tianyi.models.video_diffusion import run_cli, write_rounded_video


def load_pipeline(config):
    pipe = load_checkpoint(config, pipeline_class=TextToVideoSDPipeline)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    return pipe


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        save_video=write_rounded_video,
    )
