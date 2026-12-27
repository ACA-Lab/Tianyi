from tianyi.models.sdxl_wrong_lora.infer import load_pipeline
from tianyi.platforms.Ascend_910B.sdxl import main

if __name__ == "__main__":
    main("sdxl_wrong_lora", load_pipeline)
