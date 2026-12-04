"""Evaluate Pixal3D on the registered Google Scanned Objects table."""

import argparse
import json
from pathlib import Path

import numpy as np

from evaluation.gso_registered_data import prepare_registered_rgb
from evaluation.gso_tableware.score import chamfer
from tianyi.models.pixal3d.infer import generate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("/outputs/gso_pixal3d"))
    output = parser.parse_args().output_dir
    ((_, fixture, directory),) = prepare_registered_rgb(output, count=1)
    mesh = generate(directory / "input.png", directory / "generated.glb", seed=42)
    score = chamfer(
        mesh, directory / "reference.obj", np.asarray(fixture["gt_transform"])
    )
    metrics = {
        "metric": "GSO bbox-normalized ICP-aligned surface Chamfer-L1",
        "value": score["chamfer"],
        "object_key": fixture["object_key"],
        "sampling_points": 20000,
        "sampling_seed": 42,
        **score,
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
