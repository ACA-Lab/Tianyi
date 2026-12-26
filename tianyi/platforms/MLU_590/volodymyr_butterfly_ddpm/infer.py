"""Generate 64 × 64 butterfly images with the Volodymyr DDPM on MLU590."""

from pathlib import Path

from tianyi.platforms.MLU_590.ddpm import run

if __name__ == "__main__":
    config = (
        Path(__file__).resolve().parents[3]
        / "models/volodymyr_butterfly_ddpm/config.json"
    )
    run(config)
