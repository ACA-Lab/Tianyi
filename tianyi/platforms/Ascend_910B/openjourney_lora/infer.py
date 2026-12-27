from tianyi.models.openjourney_lora.infer import load_pipeline
from tianyi.platforms.Ascend_910B.stable_diffusion import main

if __name__ == "__main__":
    main("openjourney_lora", load_pipeline)
