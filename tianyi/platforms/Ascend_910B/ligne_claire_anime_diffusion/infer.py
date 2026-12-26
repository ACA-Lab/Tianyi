from tianyi.models.ligne_claire_anime_diffusion.infer import load_pipeline
from tianyi.platforms.Ascend_910B.stable_diffusion import main

if __name__ == "__main__":
    main("ligne_claire_anime_diffusion", load_pipeline)
