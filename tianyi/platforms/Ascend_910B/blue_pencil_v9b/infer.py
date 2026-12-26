from tianyi.models.blue_pencil_v9b.infer import load_pipeline
from tianyi.platforms.Ascend_910B.stable_diffusion import main

if __name__ == "__main__":
    main("blue_pencil_v9b", load_pipeline)
