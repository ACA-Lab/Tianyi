"""Generate 256 × 256 anime faces with the Few-shot Anime Face DDPM on MLU590."""

from pathlib import Path

from tianyi.platforms.MLU_590.ddpm import run

if __name__ == "__main__":
    config = (
        Path(__file__).resolve().parents[3]
        / "models/fewshot_anime_face_ddpm/config.json"
    )
    run(config)
