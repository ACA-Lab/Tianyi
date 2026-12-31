from diffusers.models.attention_processor import AttnProcessor

from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.ddpm import main

if __name__ == "__main__":
    with cpu_generator():
        main("ddpo_aesthetic_celebahq", processor=AttnProcessor())
