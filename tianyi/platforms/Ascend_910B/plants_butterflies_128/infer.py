from diffusers.models.attention_processor import AttnProcessor

from tianyi.platforms.Ascend_910B.ddpm import main

if __name__ == "__main__":
    main("plants_butterflies_128", processor=AttnProcessor())
