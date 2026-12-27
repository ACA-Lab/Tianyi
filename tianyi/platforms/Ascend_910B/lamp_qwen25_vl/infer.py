"""Generate LAMP camera tags on Ascend 910B."""

from unittest.mock import patch

import torch

from tianyi.models.lamp_qwen25_vl import infer
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.token_sampling import sample_token


def load_model():
    use_fp32()
    return infer.load_model(device="npu:0")


def generate(bundle, prompt, seed):
    step = 0

    def draw(probs, num_samples):
        nonlocal step
        if num_samples != 1 or probs.shape != (1, 152064):
            raise ValueError("LAMP expects one token per decoding step")
        weights = probs.detach().cpu()[0]
        if (
            not torch.isfinite(weights).all()
            or (weights < 0).any()
            or not weights.any()
        ):
            raise ValueError("Invalid LAMP token probabilities")
        token = sample_token(weights, seed, step)
        step += 1
        return torch.tensor([[token]], device=probs.device)

    with patch.object(torch, "multinomial", draw):
        return infer.generate(bundle, prompt, seed)


if __name__ == "__main__":
    infer.main(load_model=load_model, generate=generate)
