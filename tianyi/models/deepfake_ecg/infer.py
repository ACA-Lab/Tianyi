"""Generate 8-lead, 500 Hz ECG waveforms with Pulse2Pulse."""

import argparse
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel

REPO = "deepsynthbody/deepfake_ecg"
REVISION = "262e0e67c0101cd4989d7c2f66f16d6d54756e70"


def sample_noise(seed):
    torch.manual_seed(seed)
    return torch.empty((1, 8, 5000), device="cuda").uniform_(-1, 1)


@torch.inference_mode()
def generate(generator, seed, noise_fn=sample_noise):
    noise = noise_fn(seed)
    return (generator(noise) * 6000).int()[0].T.cpu().numpy()


def main(*, device="cuda", noise_fn=sample_noise):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.start < 0 or args.count < 1:
        parser.error("--start must be nonnegative and --count must be positive")

    model = (
        AutoModel.from_pretrained(REPO, revision=REVISION, trust_remote_code=True)
        .to(device)
        .eval()
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for position in range(args.start, args.start + args.count):
        signal = generate(model.model, 42 + position, noise_fn)
        np.save(args.output_dir / f"{position:04d}.npy", signal)


if __name__ == "__main__":
    main()
