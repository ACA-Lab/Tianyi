"""Generate and score the 15 X-Dance clips with SCAIL-2 on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = "scail2_q6_k"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=(MODEL,), default=MODEL)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = (args.output_dir or Path("outputs") / args.model) / "scail2-xdance-mlu590"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    container = ROOT / "scripts/run_mlu590.sh"
    runner = ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh"
    subprocess.run(
        [
            container,
            "--vbench-cpu",
            "-m",
            "evaluation.scail2_xdance._dataset",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [runner, "--requests", "/outputs/requests.jsonl"], env=env, check=True
    )
    subprocess.run(
        [
            container,
            "--vbench",
            "-m",
            "evaluation.scail2_xdance._score_MLU590",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
