from tianyi.models.openjourney.infer import load_pipeline
from tianyi.platforms.Ascend_910B.stable_diffusion import main

if __name__ == "__main__":
    main("openjourney", load_pipeline)
