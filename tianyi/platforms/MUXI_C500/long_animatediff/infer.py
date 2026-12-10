"""Generate 32-frame LongAnimateDiff clips on MetaX C500."""

from pathlib import Path

from diffusers.utils import export_to_video

from tianyi.models.animatediff_motion import load_single_file
from tianyi.models.long_animatediff import infer as reference
from tianyi.models.video_diffusion import run_cli

if __name__ == "__main__":
    run_cli(
        load_single_file,
        Path(reference.__file__).with_name("config.json"),
        export_to_video,
    )
