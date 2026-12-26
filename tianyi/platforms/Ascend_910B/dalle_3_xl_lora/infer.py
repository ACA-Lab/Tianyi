from tianyi.models.stable_diffusion_xl import load_lora_pipeline
from tianyi.platforms.Ascend_910B.sdxl import main

if __name__ == "__main__":
    main("dalle_3_xl_lora", load_lora_pipeline)
