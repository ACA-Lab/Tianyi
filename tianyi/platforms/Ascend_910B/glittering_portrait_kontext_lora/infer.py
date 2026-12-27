import torch

from tianyi.platforms.Ascend_910B.attention import fp32_attention
from tianyi.platforms.Ascend_910B.kontext import main

if __name__ == "__main__":
    with fp32_attention(dtype=torch.bfloat16, heads=24, head_dim=128):
        main("glittering_portrait_kontext_lora")
