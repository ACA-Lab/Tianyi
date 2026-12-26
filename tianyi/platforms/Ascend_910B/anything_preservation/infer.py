from tianyi.models.anything_preservation.infer import load_pipeline
from tianyi.platforms.Ascend_910B.stable_diffusion import main

if __name__ == "__main__":
    main("anything_preservation", load_pipeline)
