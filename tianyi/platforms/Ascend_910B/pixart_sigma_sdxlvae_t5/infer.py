from tianyi.models.pixart_sigma_sdxlvae_t5.infer import load_pipeline
from tianyi.platforms.Ascend_910B.pixart import main

if __name__ == "__main__":
    main("pixart_sigma_sdxlvae_t5", load_pipeline)
