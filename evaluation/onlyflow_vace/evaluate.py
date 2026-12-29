"""Run and score the ten VACE grayscale real-source motion-control cases."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main(
    *,
    model=None,
    protocol=(
        ROOT / "scripts/run_a100.sh",
        "a100-cu124-onlyflow",
        "python",
        "-m",
        "evaluation.onlyflow_vace.protocol",
    ),
    infer=ROOT / "tianyi/models/onlyflow/run.sh",
    output_dir=Path("outputs/onlyflow_vace"),
):
    parser = argparse.ArgumentParser(description=__doc__)
    if model is not None:
        parser.add_argument("--model", choices=[model], default=model)
    parser.add_argument("--output-dir", type=Path, default=output_dir)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    subprocess.run([*protocol, "prepare"], env=env, check=True)
    subprocess.run(
        [infer, "--requests", "/outputs/requests.jsonl"],
        env=env,
        check=True,
    )
    subprocess.run([*protocol, "score"], env=env, check=True)


if __name__ == "__main__":
    main()
