from tianyi.models.anything_v3_1.infer import load_pipeline
from tianyi.platforms.Ascend_910B.stable_diffusion import main

if __name__ == "__main__":
    main("anything_v3_1", load_pipeline)
