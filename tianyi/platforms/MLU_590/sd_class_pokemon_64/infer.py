"""Generate images with SD Class Pokémon 64 on MLU590."""

from pathlib import Path

from tianyi.models.sd_class_pokemon_64 import infer
from tianyi.models.unconditional_ddpm import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    run_cli(Path(infer.__file__).with_name("config.json"), device="mlu:0")
