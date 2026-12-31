from diffusers.models.attention_processor import AttnProcessor

from tianyi.platforms.Ascend_910B.ddpm import main

if __name__ == "__main__":
    main("google_ddpm_ema_celebahq", processor=AttnProcessor())
