"""Generate 128 × 128 ape avatars with the Bored Apes DDPM on MLU590."""

from pathlib import Path

from tianyi.platforms.MLU_590.ddpm import run

if __name__ == "__main__":
    config = (
        Path(__file__).resolve().parents[3] / "models/ddpm_bored_apes_128/config.json"
    )
    run(config)
