from tianyi.models.sd_anime_futuristic_armor.infer import load_pipeline
from tianyi.platforms.Ascend_910B.stable_diffusion import main

if __name__ == "__main__":
    main("sd_anime_futuristic_armor", load_pipeline)
