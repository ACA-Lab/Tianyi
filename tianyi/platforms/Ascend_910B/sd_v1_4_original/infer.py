from tianyi.models.sd_v1_4_original.infer import load_pipeline
from tianyi.platforms.Ascend_910B.attention import fp32_attention
from tianyi.platforms.Ascend_910B.stable_diffusion import main

if __name__ == "__main__":
    with fp32_attention():
        main("sd_v1_4_original", load_pipeline)
