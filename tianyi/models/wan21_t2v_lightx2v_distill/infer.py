"""Generate videos with Wan2.1 T2V LightX2V Step Distill."""

from pathlib import Path

from tianyi.models.wan_distilled_lightx2v import generate

if __name__ == "__main__":
    generate(Path(__file__).with_name("config.json"))
