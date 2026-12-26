from tianyi.models.rpg_v4.infer import load_pipeline
from tianyi.platforms.Ascend_910B.stable_diffusion import main

if __name__ == "__main__":
    main("rpg_v4", load_pipeline)
