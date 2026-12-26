from tianyi.models.waifu_diffusion_xl.infer import load_pipeline
from tianyi.platforms.Ascend_910B.sdxl import main

if __name__ == "__main__":
    main("waifu_diffusion_xl", load_pipeline)
