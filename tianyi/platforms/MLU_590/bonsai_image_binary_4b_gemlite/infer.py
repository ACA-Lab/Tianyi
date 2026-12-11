"""Generate with the Bonsai Image binary GemLite checkpoint on MLU590."""

from pathlib import Path

from tianyi.platforms.MLU_590.bonsai_gemlite import run_cli

CONFIG = (
    Path(__file__).resolve().parents[3]
    / "models/bonsai_image_binary_4b_gemlite/config.json"
)

if __name__ == "__main__":
    run_cli(CONFIG, __doc__)
