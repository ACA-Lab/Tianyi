"""Generate 24×24 CryptoGAN sprites on MLU590."""

import argparse
import hashlib
import json
from math import prod
from pathlib import Path

import numpy as np
import torch
import torch_mlu  # noqa: F401
from huggingface_hub import hf_hub_download
from torch import nn

from tianyi.models.crypto_gan import infer

WEIGHT_FILE = "variables/variables.data-00000-of-00001"
WEIGHT_SHA256 = "1bf199aa8d9a24906a712b185b9dbde546fe1547fc15f0a3158b80f40c2d81c2"


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.dense = nn.Linear(100, 6 * 6 * 256, bias=False)
        self.bn0 = nn.BatchNorm1d(6 * 6 * 256, eps=1e-3)
        self.deconv1 = nn.ConvTranspose2d(256, 128, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(128, eps=1e-3)
        self.deconv2 = nn.ConvTranspose2d(128, 64, 3, 2, bias=False)
        self.bn2 = nn.BatchNorm2d(64, eps=1e-3)
        self.deconv3 = nn.ConvTranspose2d(64, 4, 5, 2, bias=False)
        self.activate = nn.LeakyReLU(0.2)

    def forward(self, noise):
        x = self.activate(self.bn0(self.dense(noise)))
        x = x.reshape(-1, 6, 6, 256).permute(0, 3, 1, 2).contiguous()
        x = self.activate(self.bn1(self.deconv1(x)))
        x = self.activate(self.bn2(self.deconv2(x)[:, :, :12, :12]))
        return (torch.tanh(self.deconv3(x)[:, :, 1:25, 1:25]) + 1) / 2


def load_generator(checkpoint):
    shard = checkpoint.read_bytes()
    if hashlib.sha256(shard).hexdigest() != WEIGHT_SHA256:
        raise ValueError("Unexpected CryptoGAN checkpoint shard")

    # The SavedModel index places the 16 float32 tensors before the object graph.
    weights = np.frombuffer(shard, dtype="<f4", count=1_334_272)
    offset = 0

    def take(shape):
        nonlocal offset
        end = offset + prod(shape)
        value = weights[offset:end].reshape(shape)
        offset = end
        return value

    generator = Generator().eval()
    state = generator.state_dict()
    state["dense.weight"] = torch.from_numpy(take((100, 9216)).T.copy())
    for index, width, kernel in (
        (0, 9216, (3, 3, 128, 256)),
        (1, 128, (3, 3, 64, 128)),
        (2, 64, (5, 5, 4, 64)),
    ):
        for name in ("weight", "bias", "running_mean", "running_var"):
            state[f"bn{index}.{name}"] = torch.from_numpy(take((width,)).copy())
        value = take(kernel).transpose(3, 2, 0, 1).copy()
        state[f"deconv{index + 1}.weight"] = torch.from_numpy(value)
    generator.load_state_dict(state)
    return generator


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")

    config = json.loads(Path(infer.__file__).with_name("config.json").read_text())
    checkpoint = Path(
        hf_hub_download(config["repo_id"], WEIGHT_FILE, revision=config["revision"])
    )
    torch.backends.mlu.matmul.allow_tf32 = True
    torch.backends.cnnl.allow_tf32 = True
    device = "mlu:0"
    model = load_generator(checkpoint).to(device)

    rgb_dir = args.output_dir / "rgb"
    rgba_dir = args.output_dir / "rgba"
    rgb_dir.mkdir(parents=True, exist_ok=True)
    rgba_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "samples.jsonl").open("w") as manifest:
        for index in range(args.count):
            seed = args.seed + index
            noise = np.random.RandomState(seed).normal(size=(1, 100)).astype(np.float32)
            samples = model(torch.from_numpy(noise).to(device))
            rgba, rgb = infer.render(samples.permute(0, 2, 3, 1).cpu().numpy())
            name = f"{index:05d}.png"
            rgba.save(rgba_dir / name)
            rgb.save(rgb_dir / name)
            manifest.write(json.dumps({"seed": seed, "file": f"rgb/{name}"}) + "\n")


if __name__ == "__main__":
    main()
