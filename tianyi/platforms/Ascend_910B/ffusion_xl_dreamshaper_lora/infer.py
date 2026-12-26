from tianyi.models.ffusion_xl_dreamshaper_lora.infer import load_pipeline
from tianyi.platforms.Ascend_910B.sdxl import main

if __name__ == "__main__":
    main("ffusion_xl_dreamshaper_lora", load_pipeline)
