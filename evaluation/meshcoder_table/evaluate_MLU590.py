"""Run the MeshCoder office-table benchmark on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONTAINER = ROOT / "scripts/run_mlu590.sh"
MODEL = ROOT / "tianyi/platforms/MLU_590/meshcoder"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("meshcoder",), required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/meshcoder/table")
    )
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}

    score = [
        CONTAINER,
        "--meshcoder-data",
        "-m",
        "evaluation.meshcoder_table.evaluate",
        "--output-dir",
        "/outputs",
    ]
    subprocess.run(score, env=env, check=True)
    subprocess.run(
        [
            MODEL / "run.sh",
            "--points",
            "/outputs/points.npz",
            "--output",
            "/outputs/generated.py",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [MODEL / "render.sh", output / "generated.py", output / "prediction.ply"],
        env=env,
        check=True,
    )
    subprocess.run(
        [*score, "--prediction", "/outputs/prediction.ply"], env=env, check=True
    )


if __name__ == "__main__":
    main()
