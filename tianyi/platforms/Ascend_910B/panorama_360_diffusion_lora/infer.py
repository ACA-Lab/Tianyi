from tianyi.models.panorama_360_diffusion_lora.infer import load_pipeline
from tianyi.platforms.Ascend_910B.stable_diffusion import main

if __name__ == "__main__":
    main("panorama_360_diffusion_lora", load_pipeline)
