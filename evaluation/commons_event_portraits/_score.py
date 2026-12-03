"""Score the frozen event-portrait crops with full-sample Clean-FID KID."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

import cv2
import numpy as np
import torch
from cleanfid.features import build_feature_extractor
from cleanfid.fid import fid_from_feats, get_files_features

from evaluation.clean_fid.metrics import kid_subset_scores, prepare_inception


def reference_crops(folder):
    rows = json.loads(Path(__file__).with_name("references.json").read_text())
    folder.mkdir(exist_ok=True)
    headers = {
        "User-Agent": "Tianyi-Evaluation/1.0 (https://github.com/ACA-Lab/Tianyi)"
    }
    paths = []
    for row in rows:
        with urlopen(
            Request(row["thumbnail_url"], headers=headers), timeout=60
        ) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != row["thumbnail_sha256"]:
            raise ValueError(f"Wikimedia thumbnail changed: {row['source_page']}")
        source = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        x0, y0, x1, y1 = row["crop_xyxy"]
        crop = cv2.resize(
            source[y0:y1, x0:x1], (256, 256), interpolation=cv2.INTER_AREA
        )
        path = folder / row["name"]
        cv2.imwrite(str(path), crop)
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["crop_sha256"]:
            raise ValueError(f"Reference crop differs from archive: {path.name}")
        paths.append(str(path))
    return paths


def full_kid(reference, generated):
    reference = reference.astype(np.float64)
    generated = generated.astype(np.float64)
    dim = reference.shape[1]
    rr = (reference @ reference.T / dim + 1) ** 3
    gg = (generated @ generated.T / dim + 1) ** 3
    rg = (reference @ generated.T / dim + 1) ** 3
    r, g = len(reference), len(generated)
    return float(
        (rr.sum() - np.trace(rr)) / (r * (r - 1))
        + (gg.sum() - np.trace(gg)) / (g * (g - 1))
        - 2 * rg.mean()
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    options = json.loads(args.config.read_text())["evaluation"]
    output = Path("/outputs")
    refs = reference_crops(output / "reference")
    generated = sorted((output / "generated").glob("*.png"))
    expected_count = options.get("generated_count", 100)
    if len(generated) != expected_count:
        raise ValueError(
            f"Expected {expected_count} generated portraits, got {len(generated)}"
        )
    prepare_inception()
    torch.set_num_threads(4)
    device = torch.device("cpu")
    model = build_feature_extractor("clean", device=device, use_dataparallel=False)
    ref, gen = (
        get_files_features(
            files,
            model=model,
            num_workers=0,
            batch_size=options["batch_size"],
            device=device,
            mode="clean",
        )
        for files in (refs, [str(path) for path in generated])
    )
    result = {"generated_count": len(gen), "reference_count": len(ref)}
    if subset_size := options.get("kid_subset_size"):
        scores = kid_subset_scores(
            gen,
            ref,
            subset_size=subset_size,
            num_subsets=options["kid_subsets"],
            seed=options["kid_seed"],
        )
        result.update(
            kid=float(scores.mean()),
            kid_std=float(scores.std(ddof=1)),
            fid=float(fid_from_feats(ref, gen)),
        )
    else:
        result["kid"] = full_kid(ref, gen)
    np.savez_compressed(output / "inception_features.npz", reference=ref, generated=gen)
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
