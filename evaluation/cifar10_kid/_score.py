"""Score 100 generated images against the CIFAR-10 test set using Inception features."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from cleanfid import fid
from cleanfid.features import build_feature_extractor
from PIL import Image

from evaluation.clean_fid._reference import cifar_test_batch
from evaluation.clean_fid.metrics import prepare_inception


def write_reference(directory, class_index=None):
    batch = cifar_test_batch()
    for index, (flat, label) in enumerate(zip(batch[b"data"], batch[b"labels"])):
        if class_index is not None and label != class_index:
            continue
        rgb = np.asarray(flat, dtype=np.uint8).reshape(3, 32, 32).transpose(1, 2, 0)
        Image.fromarray(rgb).save(directory / f"{index:05d}.png")


def kid_subsets(generated, reference, stream):
    rng = np.random.RandomState(42)
    count = min(len(generated), len(reference), 1000)
    dims = generated.shape[1]
    scores = []
    for subset in range(100):
        ref_rows = rng.choice(len(reference), count, replace=False)
        gen_rows = rng.choice(len(generated), count, replace=False)
        x, y = reference[ref_rows], generated[gen_rows]
        within = (x @ x.T / dims + 1) ** 3 + (y @ y.T / dims + 1) ** 3
        cross = (x @ y.T / dims + 1) ** 3
        score = (
            (within.sum() - np.diag(within).sum()) / (count - 1)
            - 2 * cross.sum() / count
        ) / count
        scores.append(float(score))
        stream.write(
            json.dumps(
                {
                    "subset": subset,
                    "reference_rows": ref_rows.tolist(),
                    "generated_rows": gen_rows.tolist(),
                    "kid_mmd2": float(score),
                }
            )
            + "\n"
        )
    return float(np.mean(scores))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("/outputs"))
    args = parser.parse_args()
    protocol = json.loads(args.config.read_text())["evaluation"]
    generated = args.output_dir / "generated"
    if {p.name for p in generated.glob("*.png")} != {
        f"{i:04d}.png" for i in range(100)
    }:
        raise ValueError("Expected all 100 seed-ordered model outputs")
    prepare_inception()
    device = torch.device("cuda:0")
    extractor = build_feature_extractor(
        mode="clean", device=device, use_dataparallel=True
    )
    options = dict(
        model=extractor,
        num_workers=0,
        batch_size=protocol["batch_size"],
        device=device,
        mode="clean",
    )
    with tempfile.TemporaryDirectory() as temp:
        write_reference(Path(temp), protocol.get("class_index"))
        gen = fid.get_folder_features(str(generated), **options)
        ref = fid.get_folder_features(temp, **options)
    np.savez_compressed(
        args.output_dir / "inception_features.npz", generated=gen, reference=ref
    )
    distance = fid.frechet_distance(
        gen.mean(axis=0),
        np.cov(gen, rowvar=False),
        ref.mean(axis=0),
        np.cov(ref, rowvar=False),
    )
    with (args.output_dir / "kid_subsets.jsonl").open("w") as stream:
        kid = kid_subsets(gen, ref, stream)
    metrics = {
        "generated": len(gen),
        "reference": len(ref),
        "fid": float(distance),
        "kid": kid,
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
