"""Sample ImageNet classes with MAR-Base on Ascend 910B."""

from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download

from tianyi.models.imagenet_sampling import main
from tianyi.models.mar_base import infer
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_generator
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import normal_pair, philox_words


def load_model():
    root = snapshot_download(
        "jadechoghari/mar",
        revision="a89a6d383f64d686dd08f5438a706ef48fe44540",
        allow_patterns=["mar-base.safetensors", "kl16.safetensors"],
    )
    return infer.load_model(root=Path(root), device="npu:0")


def diffusion_noise(seed, device):
    # Each of the 64 masks runs 100 diffusion steps. A draw fits one CUDA block.
    threads = np.broadcast_to(np.arange(256, dtype=np.uint64), (400, 256))
    blocks = []
    for start in range(0, 6400, 400):
        offsets = np.arange(start, start + 400, dtype=np.uint64)[:, None]
        x, y, _, _ = philox_words(seed, threads, offsets)
        blocks.append(normal_pair(x, y)[0])
    samples = torch.from_numpy(np.concatenate(blocks)).to(device)
    offsets = iter(range(len(samples)))

    def draw(x):
        return samples[next(offsets), : x.numel()].view_as(x)

    return draw


def generate(model, vae, *, label, seed):
    model.diffloss.gen_diffusion.draw_noise = diffusion_noise(seed, "npu:0")
    return infer.generate(model, vae, label=label, seed=seed, device="npu:0")


if __name__ == "__main__":
    use_fp32()
    with cpu_generator():
        main(load_model, generate, __doc__)
