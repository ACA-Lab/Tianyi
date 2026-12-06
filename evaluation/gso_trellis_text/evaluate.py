"""Evaluate TRELLIS text meshes against two Google Scanned Objects references."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import trimesh
from scipy.spatial import cKDTree

SHARD = "https://huggingface.co/datasets/hugging-3d/google-scanned-objects/resolve/b944bf0e56d93c82652b8b7243187be237434ed4/data/gso-train-00000.tar"
CONFIGS = Path(__file__).resolve().parents[2] / "tianyi/models"


def references(fixtures, output):
    output.mkdir(parents=True, exist_ok=True)
    for row in fixtures:
        target = output / row["mesh"]
        if target.is_file():
            continue
        start = row["offset"]
        end = start + row["bytes"] - 1
        request = Request(SHARD, headers={"Range": f"bytes={start}-{end}"})
        with urlopen(request, timeout=60) as stream:
            data = stream.read(row["bytes"])
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError(f"Unexpected reference mesh: {target.name}")
        target.write_bytes(data)


def points(path, seed):
    mesh = trimesh.load(path, force="mesh", process=False)
    low, high = mesh.bounds
    mesh.vertices = (mesh.vertices - (low + high) / 2) / (high - low).max()
    return trimesh.sample.sample_surface(mesh, 10_000, seed=seed)[0]


def chamfer(generated, reference, seed):
    original = points(reference, seed)
    candidate = points(generated, seed)
    left = cKDTree(original).query(candidate, workers=4)[0]
    right = cKDTree(candidate).query(original, workers=4)[0]
    return float((left.mean() + right.mean()) / 2)


def score(fixtures, output):
    rows = []
    for seed, row in enumerate(fixtures, start=42):
        mesh = output / "meshes" / f"{row['prompt']}.obj"
        distance = chamfer(mesh, output / "reference" / row["mesh"], seed)
        rows.append({"prompt": row["prompt"], "seed": seed, "chamfer_l1": distance})
    result = {
        "metric": "GSO2 class-matched proxy Chamfer-L1",
        "value": float(np.mean([row["chamfer_l1"] for row in rows])),
        "samples": rows,
    }
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")


def main():
    from tianyi.models.trellis_text import generate, load_pipeline

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=["trellis_text_base", "trellis_text_large", "trellis_text_xlarge"],
        default="trellis_text_base",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("/outputs/gso_trellis_text")
    )
    args = parser.parse_args()
    output = args.output_dir
    config = json.loads((CONFIGS / args.model / "config.json").read_text())
    fixtures = json.loads(Path(__file__).with_name("fixtures.json").read_text())
    references(fixtures, output / "reference")
    pipe = load_pipeline(config)
    for seed, row in enumerate(fixtures, start=42):
        mesh = output / "meshes" / f"{row['prompt']}.obj"
        generate(pipe, row["prompt"], seed, mesh, steps=8)
    score(fixtures, output)


if __name__ == "__main__":
    main()
