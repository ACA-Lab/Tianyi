"""Generate a long video with Self Gradient Forcing on MetaX C500."""

from pathlib import Path

from tianyi.models.wan_author_cli import run_cli

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/self_gradient_forcing/config.json"
)

if __name__ == "__main__":
    run_cli(
        Path("/opt/tianyi/self-gradient-forcing"),
        CONFIG,
        __doc__,
        Path("/outputs/self-gradient-forcing.mp4"),
    )
