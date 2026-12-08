"""Generate 64 × 64 portraits with the official Neon EDM sampler on MLU590."""

import argparse
import hashlib
import json
import pickle
import shutil
import sys
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import torch
from huggingface_hub import hf_hub_download
from PIL import Image

from tianyi.platforms.MLU_590.precision import set_precision

MODEL = Path(__file__).resolve().parents[3] / "models/neon_edm_ffhq"
SOURCE = "https://codeload.github.com/VITA-Group/Neon/tar.gz/754f12ba7cf4f6a1e72827848e09cea9a0bd14ae"


class Denoiser:
    """Keep the sampler state in CPU float64 and denoise on MLU in float32."""

    def __init__(self, network, device):
        self.network = network
        self.device = device
        self.sigma_min = network.sigma_min
        self.sigma_max = network.sigma_max
        self.round_sigma = network.round_sigma

    def __call__(self, image, sigma, labels):
        return self.network(
            image.to(self.device, dtype=torch.float32),
            sigma.to(self.device, dtype=torch.float32),
            labels,
        ).to("cpu", dtype=torch.float64)


@torch.inference_mode()
def generate(checkpoint, sampling, seed, count, output):
    from generate import StackedRandomGenerator, edm_sampler

    device = torch.device("mlu:0")
    with Path(checkpoint).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != "20b43a1d52eb87d4af5e8bc2bbf7a49f66f0cea2d51c1a3429d25eaf4861354a":
            raise ValueError("Unexpected Neon FFHQ checkpoint digest")
        stream.seek(0)
        network = pickle.load(stream)["ema"].to(device).eval()
    denoise = Denoiser(network, device)
    output.mkdir(parents=True, exist_ok=True)
    limit = sampling["batch_size"]
    for first in range(seed, seed + count, limit):
        batch = list(range(first, min(first + limit, seed + count)))
        shape = (
            len(batch),
            network.img_channels,
            network.img_resolution,
            network.img_resolution,
        )
        noise = StackedRandomGenerator(device, batch).randn(shape, device=device)
        # S_churn is zero, so the sampler multiplies the added noise by zero.
        images = edm_sampler(
            denoise,
            noise.to("cpu", dtype=torch.float64),
            randn_like=torch.zeros_like,
            num_steps=sampling["steps"],
            S_churn=0,
        )
        rgb = (images * 127.5 + 128).clip(0, 255).to(torch.uint8).permute(0, 2, 3, 1)
        for index, image in zip(batch, rgb.numpy(), strict=True):
            Image.fromarray(image).save(output / f"{index:06d}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    config = json.loads((MODEL / "config.json").read_text())
    checkpoint = hf_hub_download(**config["checkpoint"])
    set_precision()
    with TemporaryDirectory() as directory:
        work = Path(directory)
        archive = work / "neon.tar.gz"
        with urlopen(SOURCE, timeout=60) as response, archive.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        with tarfile.open(archive) as bundle:
            bundle.extractall(work, filter="data")
        sys.path.insert(0, str(next(work.glob("Neon-*/edm"))))
        generate(checkpoint, config["sampling"], args.seed, args.count, args.output_dir)


if __name__ == "__main__":
    main()
