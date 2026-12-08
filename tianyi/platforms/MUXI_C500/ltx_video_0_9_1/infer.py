"""Generate a video with LTX-Video 0.9.1 on MetaX C500."""

from pathlib import Path

from tianyi.models.ltx_video_0_9_1 import infer
from tianyi.models.video_diffusion import run_cli

if __name__ == "__main__":
    run_cli(infer.load_pipeline, Path(infer.__file__).with_name("config.json"))
