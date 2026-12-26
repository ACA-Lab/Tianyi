"""Generate images with Stable Diffusion 3.5 Medium Q4_K_M on MLU590."""

from pathlib import Path

from tianyi.platforms.MLU_590.sd35_gguf import run

MODEL = Path(__file__).resolve().parents[3] / "models/sd35_medium_q4_k_m"
CONFIG = Path(__file__).with_name("config.json")


if __name__ == "__main__":
    run(MODEL, CONFIG, __doc__)
