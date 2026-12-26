from tianyi.models.sdxl_lora import load_pipeline
from tianyi.platforms.Ascend_910B.sdxl import main

if __name__ == "__main__":
    main("texture_synthesis_sdxl_lora", load_pipeline)
