"""Compute polynomial KID on torchvision Inception-v3 pool features."""

import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision.models import Inception_V3_Weights, inception_v3

FIXTURE = Path(__file__).with_name("references.json")
BOOTSTRAP_SEED = 20261111
BOOTSTRAP_RUNS = 2000


def references(directory):
    paths = []
    directory.mkdir(parents=True, exist_ok=True)
    for row in json.loads(FIXTURE.read_text()):
        path = directory / f"{row['artwork_id']}.img"
        if path.is_file():
            data = path.read_bytes()
        else:
            request = Request(
                row["image_url"],
                headers={
                    "User-Agent": "Tianyi/1.0 (https://github.com/ACA-Lab/Tianyi)"
                },
            )
            with urlopen(request, timeout=60) as response:
                data = response.read()
        if hashlib.sha256(data).hexdigest() != row["file_sha256"]:
            raise ValueError(f"Reference differs from the archived image: {path.name}")
        if not path.is_file():
            path.write_bytes(data)
        paths.append(path)
    return paths


@torch.inference_mode()
def features(paths, model, transform, device):
    batches = []
    for start in range(0, len(paths), 16):
        images = []
        for path in paths[start : start + 16]:
            with Image.open(path) as image:
                images.append(transform(image.convert("RGB")))
        batches.append(model(torch.stack(images).to(device)).float().cpu().numpy())
    return np.concatenate(batches).astype(np.float64)


def polynomial_kernel(x, y):
    return (x @ y.T / x.shape[1] + 1.0) ** 3


def kid(rr, gg, rg):
    n, m = len(rr), len(gg)
    return float(
        (rr.sum() - np.trace(rr)) / (n * (n - 1))
        + (gg.sum() - np.trace(gg)) / (m * (m - 1))
        - 2 * rg.mean()
    )


def metrics(reference, generated):
    rr = polynomial_kernel(reference, reference)
    gg = polynomial_kernel(generated, generated)
    rg = polynomial_kernel(reference, generated)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = []
    for _ in range(BOOTSTRAP_RUNS):
        r = rng.integers(len(reference), size=len(reference))
        g = rng.integers(len(generated), size=len(generated))
        draws.append(kid(rr[np.ix_(r, r)], gg[np.ix_(g, g)], rg[np.ix_(r, g)]))
    return {
        "kid_point": kid(rr, gg, rg),
        "bootstrap_replicates": BOOTSTRAP_RUNS,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_mean": float(np.mean(draws)),
        "bootstrap_std": float(np.std(draws, ddof=1)),
        "bootstrap_percentiles_2_5_50_97_5": np.percentile(
            draws, (2.5, 50, 97.5)
        ).tolist(),
        "n_reference": len(reference),
        "n_generated": len(generated),
    }


def score(output, *, device=None):
    ref = references(output / "references")
    gen = [output / "generated" / f"{i:04d}.png" for i in range(100)]
    weights = Inception_V3_Weights.DEFAULT
    transform = weights.transforms()
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = inception_v3(weights=weights, aux_logits=True)
    model.fc = nn.Identity()
    model.aux_logits = False
    model.AuxLogits = None
    model.eval().to(device)
    generated = features(gen, model, transform, device)
    reference = features(ref, model, transform, device)
    result = metrics(reference, generated)
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["kid_point"])


if __name__ == "__main__":
    score(Path("/outputs"))
