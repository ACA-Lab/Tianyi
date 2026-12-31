import torch

from tianyi.platforms.Ascend_910B.wan22_animate_q6_k.weights import host_weights
from tianyi.platforms.Ascend_910B.wan22_gguf import generate

if __name__ == "__main__":
    # Cached weights need the version counters disabled by inference_mode.
    with torch.no_grad():
        generate(
            "wan22_animate_q6_k",
            sampler="10",
            output="13",
            cache_keys=("4",),
            weights=host_weights,
        )
