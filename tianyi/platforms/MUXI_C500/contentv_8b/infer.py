"""Generate ContentV-8B clips with the native transformer on MetaX C500."""

from pathlib import Path

from tianyi.models.contentv_8b import infer
from tianyi.models.video_diffusion import run_cli, write_rounded_video

if __name__ == "__main__":
    run_cli(
        infer.load_pipeline,
        Path(infer.__file__).with_name("config.json"),
        write_rounded_video,
    )
