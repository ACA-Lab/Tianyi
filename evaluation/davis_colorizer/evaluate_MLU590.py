"""Generate and score the 100 DAVIS colorization windows on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluate import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("ltx23_colorizer",), required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    output = (
        args.output_dir or ROOT / "outputs" / args.model / "davis_mlu590"
    ).resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    benchmark = [ROOT / "scripts/run_mlu590.sh", "--ltx-restoration", "-m"]
    subprocess.run(
        [*benchmark, "evaluation.davis_colorizer.prepare"], env=env, check=True
    )
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh",
            "--requests",
            "/outputs/requests.jsonl",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [*benchmark, "evaluation.davis_colorizer.score"], env=env, check=True
    )


if __name__ == "__main__":
    main()
