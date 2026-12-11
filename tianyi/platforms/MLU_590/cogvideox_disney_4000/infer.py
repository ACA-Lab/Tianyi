"""Generate CogVideoX Disney 4000 clips on MLU590."""

from pathlib import Path

from tianyi.platforms.MLU_590.cogvideox_disney import run

if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run(models / "cogvideox_disney_4000/config.json")
