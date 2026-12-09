"""Generate a video with AnyFlow FAR Wan 14B."""

from pathlib import Path

from diffusers.utils import export_to_video
from far.pipelines.pipeline_far_wan_anyflow import FARWanAnyFlowPipeline

from tianyi.models.anyflow_video import load_components
from tianyi.models.video_diffusion import run_cli


def load_pipeline(config):
    pipe = load_components(config, FARWanAnyFlowPipeline, use_fast_tokenizer=False)
    pipe.vae.enable_tiling()
    return pipe


def main():
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        save_video=export_to_video,
    )


if __name__ == "__main__":
    main()
