from tianyi.models.apple_sd14_cuda.infer import load_pipeline
from tianyi.platforms.Ascend_910B.stable_diffusion import main

if __name__ == "__main__":
    main("apple_sd14_cuda", load_pipeline)
