from tianyi.models.hitokomoru_diffusion_v2.infer import load_pipeline
from tianyi.platforms.Ascend_910B.stable_diffusion import main

if __name__ == "__main__":
    main("hitokomoru_diffusion_v2", load_pipeline)
