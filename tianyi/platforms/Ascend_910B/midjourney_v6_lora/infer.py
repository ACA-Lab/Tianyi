from tianyi.models.midjourney_v6_lora.infer import load_pipeline
from tianyi.platforms.Ascend_910B.stable_diffusion import main

if __name__ == "__main__":
    main("midjourney_v6_lora", load_pipeline)
