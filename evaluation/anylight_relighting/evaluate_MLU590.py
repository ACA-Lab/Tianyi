"""Evaluate AnyLight with the paired HY3D-Bench relighting protocol."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONTAINER = ROOT / "scripts/run_mlu590.sh"
DATASET = "evaluation.anylight_relighting._dataset"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("anylight",))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--dataset-dir", type=Path, help="Use the original 50 reference pairs."
    )
    args = parser.parse_args()

    source = "archived" if args.dataset_dir else "recreated"
    output = (args.output_dir or Path("outputs") / args.model).resolve() / source
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    prepare = [sys.executable, "-m", DATASET, output]
    if args.dataset_dir:
        prepare.extend(["--dataset-dir", args.dataset_dir.resolve()])
    else:
        subprocess.run(
            [CONTAINER, "-m", DATASET, "/outputs", "--recreate"], env=env, check=True
        )
        subprocess.run(
            [
                CONTAINER,
                "--qwen-edit-offload",
                "-m",
                "evaluation.anylight_relighting._preview",
            ],
            env=env,
            check=True,
        )
    subprocess.run(prepare, cwd=ROOT, check=True)
    launcher = ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh"
    subprocess.run(
        [launcher, "--requests", "/outputs/requests.jsonl"], env=env, check=True
    )
    subprocess.run(
        [CONTAINER, "--imgedit-native", "-m", "evaluation.imgedit._judge_MLU590"],
        env=env,
        check=True,
    )
    result = output / "metrics.json"
    metrics = json.loads(result.read_text())
    result.write_text(json.dumps({**metrics, "reference_set": source}, indent=2) + "\n")


if __name__ == "__main__":
    main()
