"""Run the 16-frame ActionBench example on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path
from urllib.request import urlretrieve

ROOT = Path(__file__).resolve().parents[2]
SAMPLE = "000-000_03b69da8d2c94b5999bcf2605ee2ecd9"
DATASET = "facebook/actionbench"
REVISION = "7a271c2c3840ccd0580d70cf44215ddc65ad3e88"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["actionmesh"])
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/actionmesh/actionbench")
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
                ROOT / "tianyi/platforms/MLU_590/actionmesh/run.sh",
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
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--actionmesh",
            "/opt/tianyi/actionmesh/actionbench/evaluate_dataset.py",
            "--gt_root",
            "/outputs/data",
            "--pred_root",
            "/outputs/predictions",
            "--output_csv",
            "/outputs/actionbench.csv",
            "--device",
            "mlu",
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
