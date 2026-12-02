"""Compute the two original Inception pool3 distribution metrics on an A100."""

import fcntl
import itertools
import json
import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from PIL import Image
from pytorch_fid.inception import FID_WEIGHTS_URL, InceptionV3
from scipy import linalg
from torchvision.transforms.functional import to_tensor

from ._references import RASTER_DIGESTS, reference_images

INCEPTION_SHA256 = "6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2"
OUTPUT = Path("/outputs")


def inception():
    checkpoint = (
        Path(torch.hub.get_dir()) / "checkpoints" / FID_WEIGHTS_URL.rsplit("/", 1)[-1]
    )
    if not checkpoint.exists():
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(
            FID_WEIGHTS_URL, str(checkpoint), hash_prefix=INCEPTION_SHA256
        )
    return (
        InceptionV3(
            [InceptionV3.BLOCK_INDEX_BY_DIM[2048]],
            resize_input=True,
            normalize_input=True,
            use_fid_inception=True,
        )
        .to("cuda")
        .eval()
    )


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
def embed(model, images, size):
    features = []
    while batch := list(itertools.islice(images, 64)):
        if size == 32:
            # The 32px protocol moved already-normalized float tensors to the GPU.
            tensors = torch.stack([to_tensor(image) for image in batch]).to("cuda")
        else:
            pixels = [
                torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).contiguous()
                for image in batch
            ]
            tensors = torch.stack(pixels).to("cuda").float().div_(255)
        features.append(model(tensors)[0].squeeze(-1).squeeze(-1).cpu().numpy())
    return np.concatenate(features)


def reference_features(model, size):
    directory = Path(torch.hub.get_dir()) / "tianyi-nouns"
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"pool3-{INCEPTION_SHA256}-{RASTER_DIGESTS[size]}.npy"
    with target.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if target.is_file():
            return np.load(target, allow_pickle=False)
        values = embed(model, reference_images(size), size)
        with NamedTemporaryFile(dir=directory, delete=False) as temporary:
            try:
                np.save(temporary, values)
                temporary.flush()
                os.replace(temporary.name, target)
            finally:
                Path(temporary.name).unlink(missing_ok=True)
        return values


def fid(generated, reference):
    difference = generated.mean(0) - reference.mean(0)
    g_cov = np.cov(generated, rowvar=False)
    r_cov = np.cov(reference, rowvar=False)
    root, _ = linalg.sqrtm(g_cov.dot(r_cov), disp=False)
    if not np.isfinite(root).all():
        ridge = np.eye(2048) * 1e-6
        root = linalg.sqrtm((g_cov + ridge).dot(r_cov + ridge))
    return float(difference.dot(difference) + np.trace(g_cov + r_cov - 2 * root.real))


def kernel(x, y):
    return (x @ y.T / 2048.0 + 1.0) ** 3


def kid(generated, reference):
    rng = np.random.RandomState(42)
    generated = torch.from_numpy(generated).to("cuda", torch.float64)
    reference = torch.from_numpy(reference).to("cuda", torch.float64)
    values = []
    for _ in range(100):
        x = generated[rng.choice(len(generated), 1000, replace=False)]
        y = reference[rng.choice(len(reference), 1000, replace=False)]
        xx, yy, xy = kernel(x, x), kernel(y, y), kernel(x, y)
        value = (
            (xx.sum() - xx.diagonal().sum()) / (1000 * 999)
            + (yy.sum() - yy.diagonal().sum()) / (1000 * 999)
            - 2 * xy.mean()
        )
        values.append(value.item())
    return float(np.mean(values)), float(np.std(values, ddof=1))


def main(size):
    if size == 256:
        torch.set_num_threads(4)
        torch.set_num_interop_threads(4)
    model = inception()
    generated = embed(model, generated_images(OUTPUT / "generated", size), size)
    reference = reference_features(model, size)
    mean, std = kid(generated, reference)
    result = {
        "fid": fid(generated, reference),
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
    main(int(sys.argv[1]))
