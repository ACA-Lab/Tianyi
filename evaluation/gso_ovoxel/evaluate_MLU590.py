"""Evaluate a TRELLIS.2 native mesh against the GSO tableware scan on MLU590."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def evaluate(output):
    import numpy as np

    from evaluation.gso_ovoxel.score import score
    from evaluation.gso_tableware.data import prepare
    from tianyi.platforms.MLU_590.trellis2_4b.infer import run

    image, reference, transform = prepare(output / "inputs")
    geometry = output / "geometry.npz"
    run(image, geometry)
    with np.load(geometry) as data:
        metrics = score(data["vertices"], reference, np.asarray(transform))
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("trellis2_4b",))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--in-container", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.in_container:
        evaluate(Path("/outputs"))
        return
    output = args.output_dir or ROOT / "outputs" / args.model / "gso-mlu590"
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--trellis2",
            "-m",
            "evaluation.gso_ovoxel.evaluate_MLU590",
            "--model",
            args.model,
            "--in-container",
        ],
        check=True,
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())},
    )


if __name__ == "__main__":
    main()
