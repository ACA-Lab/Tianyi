"""Generate a 384p video with Pyramid-Flow MiniFlux."""

from pathlib import Path

from tianyi.models.pyramid_video import ProjectedPyramidFlow, run_cli

if __name__ == "__main__":
    run_cli(Path(__file__).with_name("config.json"), ProjectedPyramidFlow)
