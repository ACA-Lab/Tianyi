from tianyi.models.segmoe_sd_4x2_v0.infer import load_pipeline
from tianyi.platforms.Ascend_910B.sdxl import main

if __name__ == "__main__":
    main("segmoe_sd_4x2_v0", load_pipeline, exact_geglu=False)
