from tianyi.platforms.Ascend_910B.attention import fp32_attention
from tianyi.platforms.Ascend_910B.realistic_vision import main

if __name__ == "__main__":
    with fp32_attention():
        main("realistic_vision_v4_0_novae")
