"""Generate ImageNet samples with TerDiT 600M on Ascend 910B."""

import numpy as np
import torch
import torch_npu  # noqa: F401
from models import TernaryColumnParallelLinear, TernaryRowParallelLinear

from tianyi.models.imagenet_sampling import main
from tianyi.models.terdit_600m import infer
from tianyi.platforms.Ascend_910B.noise import normal_block


@torch.no_grad()
def load_model():
    dit, vae, diffusion, class_ids, side = infer.load_model("cpu")
    for layer in dit.modules():
        if isinstance(layer, (TernaryColumnParallelLinear, TernaryRowParallelLinear)):
            weights = layer.alphas * layer.get_ternary_weights()
            layer.register_buffer("decoded", weights, persistent=False)
    return dit.to("npu:0"), vae.to("npu:0"), diffusion, class_ids, side


@torch.no_grad()
def generate(dit, vae, diffusion, class_ids, side, *, label, seed):
    torch.manual_seed(seed)
    torch.npu.manual_seed_all(seed)
    device = next(dit.parameters()).device
    noise = normal_block(seed, (1, 4, side, side), 0)
    # The sampler draws noise for both guidance branches at every step.
    draws = [
        normal_block(seed, (2, 4, side, side), i + 1)
        for i in range(diffusion.num_timesteps)
    ]
    steps = iter(torch.from_numpy(np.stack(draws)).to(device))
    diffusion.step_noise = lambda _: next(steps)
    return infer.sample(
        dit, vae, diffusion, class_ids, torch.from_numpy(noise).to(device), label=label
    )


if __name__ == "__main__":
    torch.npu.set_device(0)
    torch.npu.matmul.allow_hf32 = True
    torch.npu.conv.allow_hf32 = True
    main(load_model, generate, __doc__)
