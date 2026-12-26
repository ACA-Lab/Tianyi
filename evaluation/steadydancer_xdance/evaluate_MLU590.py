"""Generate and score the 15 X-Dance pairs on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUN_MLU = ROOT / "scripts/run_mlu590.sh"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("steadydancer_gguf",), required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    output = args.output_dir or Path("outputs") / args.model / "xdance-mlu590"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    runner = ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh"
    subprocess.run(
        [
            RUN_MLU,
            "--vbench",
            "-m",
            "evaluation.steadydancer_xdance.protocol",
            "prepare",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [runner, "--requests", "/outputs/requests.jsonl"], env=env, check=True
    )
    subprocess.run(
        [RUN_MLU, "--vbench", "-m", "evaluation.steadydancer_xdance._score_MLU590"],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
