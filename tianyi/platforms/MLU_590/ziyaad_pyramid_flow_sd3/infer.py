"""Generate 384p Ziyaad30 Pyramid-Flow SD3 videos on MLU590."""

from pathlib import Path

from tianyi.models.pyramid_video import run_cli
from tianyi.models.ziyaad_pyramid_flow_sd3.infer import JitteredPyramidFlow
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/ziyaad_pyramid_flow_sd3/config.json"
)


if __name__ == "__main__":
    set_precision()
    run_cli(CONFIG, JitteredPyramidFlow, device="mlu", prefix_seed=2342)
