"""Generate 256 × 256 microscopy images with DDPM Iris on MLU590."""

from pathlib import Path

from tianyi.platforms.MLU_590.ddpm import run

if __name__ == "__main__":
    config = Path(__file__).resolve().parents[3] / "models/ddpm_iris_256/config.json"
    run(config)
