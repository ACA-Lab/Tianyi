"""Generate CogVideoX Disney 3000 clips on MLU590."""

from pathlib import Path

from tianyi.platforms.MLU_590.cogvideox_disney import run

if __name__ == "__main__":
    models = Path(__file__).resolve().parents[3] / "models"
    run(models / "cogvideox_disney_3000/config.json")
