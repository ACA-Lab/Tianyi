"""Evaluate Kiwi-Edit on the 15 LOVEU videos on Ascend 910B."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/kiwi_edit_5b/loveu-tgve15_ascend910b"),
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
        "TIANYI_ASCEND_PYTHONPATH": "/opt/sd1",
    }
    benchmark = [
        "bash",
        ROOT / "scripts/run_ascend910b.sh",
        "-m",
        "evaluation.kiwi_loveu._benchmark",
    ]
    if not args.score_only:
        subprocess.run([*benchmark, "prepare"], env=env, check=True)
        subprocess.run(
            [
                ROOT / "tianyi/platforms/Ascend_910B/kiwi_edit_5b/run.sh",
                "--requests",
                "/outputs/requests.jsonl",
            ],
            env=env,
            check=True,
        )
    subprocess.run([*benchmark, "score", "--device", "cpu"], env=env, check=True)


if __name__ == "__main__":
    main()
