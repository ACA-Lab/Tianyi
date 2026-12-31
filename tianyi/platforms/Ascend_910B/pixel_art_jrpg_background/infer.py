from diffusers.models.attention_processor import AttnProcessor

from tianyi.platforms.Ascend_910B.ddpm import main

if __name__ == "__main__":
    main("pixel_art_jrpg_background", processor=AttnProcessor())
