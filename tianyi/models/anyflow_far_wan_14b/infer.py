"""Generate a video with AnyFlow FAR Wan 14B."""

from pathlib import Path

from far.pipelines.pipeline_far_wan_anyflow import FARWanAnyFlowPipeline

from tianyi.models.anyflow_video import load_components
from tianyi.models.video_diffusion import run_cli, write_rounded_video


def load_pipeline(config):
    pipe = load_components(config, FARWanAnyFlowPipeline)
    pipe.vae.enable_tiling()
    return pipe


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        save_video=write_rounded_video,
    )
