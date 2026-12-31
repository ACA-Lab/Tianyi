import torch

from tianyi.platforms.Ascend_910B.wan22_gguf import generate

if __name__ == "__main__":
    with torch.inference_mode():
        generate(
            "wan22_i2v_a14b_q6_k",
            sampler="10",
            seed_field="noise_seed",
            output="14",
            cache_keys=("8", "9", "15"),
            fp8_text_encoder=False,
        )
