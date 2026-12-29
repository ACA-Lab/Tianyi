"""Evaluate TRELLIS text meshes against two Google Scanned Objects references."""

import argparse
import json
from pathlib import Path

import numpy as np

from evaluation.gso_trellis_text.protocol import FIXTURES, chamfer, references

CONFIGS = Path(__file__).resolve().parents[2] / "tianyi/models"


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


def main(*, device="cuda"):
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
    fixtures = json.loads(FIXTURES.read_text())
    references(fixtures, output / "reference")
    pipe = load_pipeline(config, device=device)
    for seed, row in enumerate(fixtures, start=42):
        mesh = output / "meshes" / f"{row['prompt']}.obj"
        generate(pipe, row["prompt"], seed, mesh, steps=8)
    score(fixtures, output)


if __name__ == "__main__":
    main()
