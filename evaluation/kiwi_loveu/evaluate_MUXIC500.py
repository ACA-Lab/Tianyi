"""Evaluate Kiwi-Edit on the 15 LOVEU videos on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/kiwi_edit_5b/loveu-tgve15")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
        "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/transformers-4.57:/opt/tianyi/av-17.1",
    }
    benchmark = [
        ROOT / "scripts/run_muxic500.sh",
        "--cpu",
        "-m",
        "evaluation.kiwi_loveu._benchmark",
    ]
    if not args.score_only:
        subprocess.run([*benchmark, "prepare"], env=env, check=True)
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500/kiwi_edit_5b/run.sh",
                "--requests",
                "/outputs/requests.jsonl",
            ],
            env=env,
            check=True,
        )
    subprocess.run([*benchmark, "score", "--device", "cpu"], env=env, check=True)


if __name__ == "__main__":
    main()
