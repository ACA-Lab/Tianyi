"""Capture the VCTK proxy's initial BF16 tensors on an A100."""

import argparse
import hashlib
import json
from pathlib import Path

import torch


def noise_hash(value):
    return hashlib.sha256(
        value.contiguous().view(torch.uint16).numpy().tobytes()
    ).hexdigest()


def verified_noise(directory, sample):
    path = directory / f"{sample['id']}.pt"
    value = torch.load(path, map_location="cpu", weights_only=True)
    if value.dtype != torch.bfloat16 or noise_hash(value) != sample["noise_sha256"]:
        raise ValueError(f"Unexpected initial noise for {sample['id']}")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    cases = json.loads(Path(__file__).with_name("cases.json").read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    for case in cases:
        seed = torch.Generator(device="cuda").manual_seed(case["seed"])
        shape = (1, 16, case["latent_frames"], 60, 104)
        value = torch.randn(
            shape, generator=seed, device="cuda", dtype=torch.bfloat16
        ).cpu()
        if noise_hash(value) != case["noise_sha256"]:
            raise ValueError(f"CUDA random stream differs for {case['id']}")
        torch.save(value, args.output / f"{case['id']}.pt")


if __name__ == "__main__":
    main()
