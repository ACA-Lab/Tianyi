from tianyi.models.dungeons_and_diffusion.infer import load_pipeline
from tianyi.platforms.Ascend_910B.stable_diffusion import main

if __name__ == "__main__":
    main("dungeons_and_diffusion", load_pipeline)
