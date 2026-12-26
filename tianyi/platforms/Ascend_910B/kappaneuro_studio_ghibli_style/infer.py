from tianyi.models.diffusion_lora import load_pipeline
from tianyi.platforms.Ascend_910B.sdxl import main

if __name__ == "__main__":
    main("kappaneuro_studio_ghibli_style", load_pipeline)
