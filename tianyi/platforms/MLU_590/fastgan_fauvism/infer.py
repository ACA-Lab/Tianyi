"""Generate Fauvist still lifes with FastGAN on MLU590."""

from pathlib import Path

from tianyi.platforms.MLU_590.fastgan_noise import run

if __name__ == "__main__":
    run(Path(__file__).resolve().parents[3] / "models/fastgan_fauvism/config.json")
