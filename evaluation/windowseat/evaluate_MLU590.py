"""Evaluate WindowSeat on Nature, Real20 and SIR2-500 with MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("windowseat",), required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/windowseat-mlu590"
    )
    output = parser.parse_args().output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}

    launcher = [ROOT / "scripts/run_mlu590.sh", "--windowseat"]
    subprocess.run(
        [*launcher, "-m", "evaluation.windowseat.prepare"], env=env, check=True
    )
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MLU_590/windowseat/run.sh",
            "--requests",
            "/outputs/requests.jsonl",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            *launcher,
            "-c",
            "from pathlib import Path; from tianyi.platforms.MLU_590.precision import set_precision; "
            "from evaluation.windowseat.score import score; set_precision(); score(Path('/outputs'))",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
