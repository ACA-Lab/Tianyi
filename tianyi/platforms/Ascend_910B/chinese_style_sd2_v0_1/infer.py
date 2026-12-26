from tianyi.models.chinese_style_sd2_v0_1.infer import load_pipeline
from tianyi.platforms.Ascend_910B.stable_diffusion import main

if __name__ == "__main__":
    main("chinese_style_sd2_v0_1", load_pipeline)
