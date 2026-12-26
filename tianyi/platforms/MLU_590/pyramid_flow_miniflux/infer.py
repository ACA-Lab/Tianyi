"""Generate 384p Pyramid-Flow MiniFlux videos on MLU590."""

from pathlib import Path

from tianyi.models.pyramid_video import ProjectedPyramidFlow, run_cli
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/pyramid_flow_miniflux/config.json"
)


if __name__ == "__main__":
    set_precision()
    run_cli(CONFIG, ProjectedPyramidFlow, device="mlu", prefix_seed=0)
