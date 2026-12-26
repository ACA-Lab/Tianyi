"""Evaluate one ActionMesh sequence on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path
from urllib.request import urlretrieve

from evaluation.actionmesh_actionbench.evaluate import DATASET, REVISION, ROOT, SAMPLE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/actionmesh/actionbench_c500"
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    fixtures = [f"data/{SAMPLE}/surfaces.npy"]
    if not args.score_only:
        fixtures.extend(f"data/{SAMPLE}/imgs/{frame:02d}.png" for frame in range(16))
    source = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}"
    for fixture in fixtures:
        destination = output / fixture
        destination.parent.mkdir(parents=True, exist_ok=True)
        urlretrieve(f"{source}/{fixture}", destination)
    if not args.score_only:
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500/actionmesh/run.sh",
                "--input",
                f"/outputs/data/{SAMPLE}/imgs",
                "--output-dir",
                f"/outputs/predictions/{SAMPLE}",
                "--seed",
                "42",
            ],
            env=env,
            check=True,
        )
    env["TIANYI_MUXI_PYTHONPATH"] = "/opt/tianyi/actionmesh:/opt/tianyi/actionmesh/deps"
    env["TIANYI_MUXI_OMP_NUM_THREADS"] = "1"
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "--cpu",
            "/opt/tianyi/actionmesh/actionbench/evaluate_dataset.py",
            "--gt_root",
            "/outputs/data",
            "--pred_root",
            "/outputs/predictions",
            "--output_csv",
            "/outputs/actionbench.csv",
            "--device",
            "cpu",
            "--n_pts_icp",
            "10000",
            "--n_pts_chamfer",
            "100000",
            "--seed",
            "42",
            "--recompute",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
