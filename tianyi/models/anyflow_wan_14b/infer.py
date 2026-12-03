"""Generate a video with AnyFlow Wan 14B."""

from pathlib import Path

from diffusers.utils import export_to_video
from far.pipelines.pipeline_wan_anyflow import WanAnyFlowPipeline

from tianyi.models.anyflow_video import load_components
from tianyi.models.video_diffusion import run_cli


def load_pipeline(config):
    pipe = load_components(config, WanAnyFlowPipeline)
    pipe.vae.enable_tiling()
    return pipe


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        save_video=export_to_video,
    )
