from tianyi.models.sdxl_lightning_4step_unet.infer import load_pipeline
from tianyi.platforms.Ascend_910B.sdxl import main

if __name__ == "__main__":
    main("sdxl_lightning_4step_unet", load_pipeline)
