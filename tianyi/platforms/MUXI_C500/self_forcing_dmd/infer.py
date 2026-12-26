"""Generate an 81-frame video with Self-Forcing DMD on MetaX C500."""

from pathlib import Path

from tianyi.models.self_forcing_dmd import infer
from tianyi.models.wan_author_cli import run_cli

if __name__ == "__main__":
    run_cli(
        Path("/opt/tianyi/self-forcing"),
        Path(infer.__file__).with_name("config.json"),
        __doc__,
        Path("/outputs/self-forcing.mp4"),
    )
