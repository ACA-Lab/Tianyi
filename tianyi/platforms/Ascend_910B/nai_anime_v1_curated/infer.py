from tianyi.models.nai_anime import load_pipeline
from tianyi.platforms.Ascend_910B.stable_diffusion import main

if __name__ == "__main__":
    main("nai_anime_v1_curated", loader=load_pipeline)
