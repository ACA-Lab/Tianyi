"""Evaluate InstantMesh on the first ten registered GSO objects on MetaX C500."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = Path("/outputs")


def prepare():
    from evaluation.gso_registered_data import prepare_registered_rgb

    jobs = [
        {
            "image": str(directory / "input.png"),
            "output": str(directory / "mesh.obj"),
            "seed": row["seed"],
        }
        for _, row, directory in prepare_registered_rgb(OUTPUT, count=10)
    ]
    (OUTPUT / "requests.json").write_text(json.dumps(jobs, indent=2) + "\n")


def score():
    import numpy as np

    from evaluation.gso_registered_data import prepare_registered_rgb
    from evaluation.gso_similarity import score_mesh

    scores = []
    for _, row, directory in prepare_registered_rgb(OUTPUT, count=10):
        result = score_mesh(
            directory / "mesh.obj",
            directory / "reference.obj",
            np.asarray(row["gt_transform"]),
        )
        scores.append({"object_key": row["object_key"], "seed": row["seed"], **result})
    metrics = {
        "metric": "GSO symmetric squared Chamfer",
        "value": float(np.mean([row["squared_chamfer"] for row in scores])),
        "score_count": len(scores),
        "objects": scores,
    }
    (OUTPUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


def evaluate(output):
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(output.resolve()),
        "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/instantmesh/deps:/opt/tianyi/trellis2/deps",
    }
    cpu = [
        ROOT / "scripts/run_muxic500.sh",
        "--cpu",
        "-m",
        "evaluation.gso_instantmesh.evaluate_MUXIC500",
    ]
    run = ROOT / "tianyi/platforms/MUXI_C500/instantmesh/run.sh"
    subprocess.run([*cpu, "prepare"], env=env, check=True)
    subprocess.run([run, "--requests", "/outputs/requests.json"], env=env, check=True)
    subprocess.run([*cpu, "score"], env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", choices=("prepare", "score"))
    parser.add_argument("--model", choices=("instantmesh",), default="instantmesh")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
    elif args.stage == "score":
        score()
    else:
        evaluate(args.output_dir or ROOT / "outputs" / args.model / "gso_instantmesh")


if __name__ == "__main__":
    main()
