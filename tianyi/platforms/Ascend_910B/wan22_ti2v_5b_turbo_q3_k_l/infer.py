import torch

from tianyi.platforms.Ascend_910B.wan22_gguf import generate

if __name__ == "__main__":
    with torch.inference_mode():
        generate(
            "wan22_ti2v_5b_turbo_q3_k_l",
            sampler="9",
            output="12",
            cache_keys=("2", "6"),
        )
