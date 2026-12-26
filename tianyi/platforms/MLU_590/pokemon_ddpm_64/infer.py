"""Sample Pokémon DDPM 64 on MLU590."""

from pathlib import Path

from tianyi.platforms.MLU_590.pokemon_ddpm import run

if __name__ == "__main__":
    run(Path(__file__).resolve().parents[3] / "models/pokemon_ddpm_64/config.json")
