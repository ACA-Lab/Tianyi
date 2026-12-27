from tianyi.models.something_v2.infer import load_pipeline
from tianyi.platforms.Ascend_910B.stable_diffusion import main

if __name__ == "__main__":
    main("something_v2", load_pipeline)
