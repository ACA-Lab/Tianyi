from tianyi.platforms.Ascend_910B.attention import fp32_attention
from tianyi.platforms.Ascend_910B.stable_diffusion import main

if __name__ == "__main__":
    with fp32_attention():
        main("cool_japan_diffusion_for_learning_2_0")
