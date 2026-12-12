"""Generate video with CogVideoX1.5-5B."""

from functools import partial
from pathlib import Path

from tianyi.models.cogvideo_checkpoint import load_pipeline
from tianyi.models.video_diffusion import run_cli


def main(*, request_inputs=None):
    from diffusers import CogVideoXPipeline

    run_cli(
        partial(load_pipeline, pipeline_class=CogVideoXPipeline),
        Path(__file__).with_name("config.json"),
        request_inputs=request_inputs,
    )


if __name__ == "__main__":
    main()
