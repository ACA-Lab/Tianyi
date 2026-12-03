"""Measure full-sample polynomial KID using Clean-FID Inception features."""

import json
from pathlib import Path

import numpy as np
import torch
from cleanfid.features import build_feature_extractor
from cleanfid.fid import get_files_features

from evaluation.clean_fid.metrics import prepare_inception
from evaluation.inaturalist_photos import load_photos


def kid(reference, generated):
    dimension = reference.shape[1]
    rr = (reference @ reference.T / dimension + 1) ** 3
    gg = (generated @ generated.T / dimension + 1) ** 3
    rg = (reference @ generated.T / dimension + 1) ** 3
    n, m = len(reference), len(generated)
    return float(
        (rr.sum() - np.trace(rr)) / (n * (n - 1))
        + (gg.sum() - np.trace(gg)) / (m * (m - 1))
        - 2 * rg.mean()
    )


def score(output):
    torch.set_num_threads(4)
    fixture = Path(__file__).with_name("images.jsonl")
    _, references = load_photos(fixture, output / "references", url_field="photo_url")
    generated = [output / "generated" / f"{index:04d}.png" for index in range(100)]
    prepare_inception()
    device = torch.device("cpu")
    model = build_feature_extractor("clean", device=device, use_dataparallel=False)
    options = {"model": model, "device": device, "mode": "clean", "num_workers": 0}
    ref = get_files_features(
        list(map(str, references)), batch_size=4, **options
    ).astype(np.float64)
    gen = get_files_features(list(map(str, generated)), batch_size=8, **options).astype(
        np.float64
    )
    np.savez_compressed(output / "features.npz", reference=ref, generated=gen)
    result = {
        "kid": kid(ref, gen),
        "reference_count": len(ref),
        "generated_count": len(gen),
    }
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    score(Path("/outputs"))
