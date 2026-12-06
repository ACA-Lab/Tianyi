"""Generate images with SD Class Pokémon 32 on MLU590."""

from tianyi.models.sd_class_pokemon_32.infer import main
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    set_precision()
    main(device="mlu:0")
