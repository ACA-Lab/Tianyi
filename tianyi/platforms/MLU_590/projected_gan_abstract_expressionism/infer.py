"""Generate abstract expressionist paintings with Projected GAN on MLU590."""

from pathlib import Path

from tianyi.platforms.MLU_590.projected_gan import run

if __name__ == "__main__":
    run(
        Path(__file__).resolve().parents[3]
        / "models/projected_gan_abstract_expressionism/config.json"
    )
