"""Generate Wan2.2 UnifiedReward Flex clips on MetaX C500."""

from pathlib import Path

from tianyi.models.video_diffusion import run_cli
from tianyi.models.wan22_unifiedreward_flex.infer import load_pipeline

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/wan22_unifiedreward_flex/config.json"
)

if __name__ == "__main__":
    run_cli(load_pipeline, CONFIG)
