"""Compute the original Inception pool3 distribution metrics."""

import argparse
import fcntl
import itertools
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor

from evaluation.pytorch_fid_features import (
    INCEPTION_SHA256,
    frechet_distance,
    load_inception,
    polynomial_kid,
)

from ._references import RASTER_DIGESTS, reference_images

OUTPUT = Path("/outputs")


def generated_images(output, size):
    manifest = (output / "samples.jsonl").read_text().splitlines()
    if len(manifest) != 10000:
        raise ValueError(f"Expected 10,000 generated samples, found {len(manifest)}")
    for line in manifest:
        file = output / json.loads(line)["file"]
        with Image.open(file) as source:
            image = source.convert("RGB")
        if image.size != (size, size):
            image = image.resize((size, size), Image.Resampling.NEAREST)
        yield image


@torch.inference_mode()
def embed(model, images, size, batch_size):
    device = next(model.parameters()).device
    features = []
    while batch := list(itertools.islice(images, batch_size)):
        if size == 32:
            # The 32px protocol moved already-normalized float tensors to the GPU.
            tensors = torch.stack([to_tensor(image) for image in batch]).to(device)
        else:
            pixels = [
                torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).contiguous()
                for image in batch
            ]
            tensors = torch.stack(pixels).to(device).float().div_(255)
        features.append(model(tensors)[0].squeeze(-1).squeeze(-1).cpu().numpy())
    return np.concatenate(features)


def reference_features(model, size, batch_size):
    directory = Path(torch.hub.get_dir()) / "tianyi-nouns"
    device = next(model.parameters()).device.type
    if device != "cuda":
        directory /= device
    if batch_size != 64:
        directory /= f"batch-{batch_size}"
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"pool3-{INCEPTION_SHA256}-{RASTER_DIGESTS[size]}.npy"
    with target.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if target.is_file():
            return np.load(target, allow_pickle=False)
        values = embed(model, reference_images(size), size, batch_size)
        with NamedTemporaryFile(dir=directory, delete=False) as temporary:
            try:
                np.save(temporary, values)
                temporary.flush()
                os.replace(temporary.name, target)
            finally:
                Path(temporary.name).unlink(missing_ok=True)
        return values


def main(size, device="cuda", batch_size=64, kid_device=None):
    if size == 256:
        torch.set_num_threads(4)
        torch.set_num_interop_threads(4)
    if device == "npu:0":
        from tianyi.platforms.Ascend_910B.device import use_fp32

        use_fp32()
    model = load_inception(device)
    generated = embed(
        model, generated_images(OUTPUT / "generated", size), size, batch_size
    )
    reference = reference_features(model, size, batch_size)
    mean, std = polynomial_kid(generated, reference, device=kid_device or device)
    result = {
        "fid": frechet_distance(generated, reference),
        "kid_mean": mean,
        "kid_std": std,
        "generated_count": len(generated),
        "reference_count": len(reference),
        "feature_raster": size,
        "kid_subsets": 100,
        "kid_subset_size": 1000,
        "kid_seed": 42,
    }
    (OUTPUT / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", type=int, choices=RASTER_DIGESTS)
    parser.add_argument("--device", choices=("cuda", "cpu", "npu:0"), default="cuda")
    parser.add_argument("--kid-device", choices=("cuda", "cpu"))
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    main(args.size, args.device, args.batch_size, args.kid_device)
