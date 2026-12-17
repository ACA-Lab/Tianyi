"""Evaluate Granite WxC on the first 100 official ECCC test pairs."""

import argparse
import os
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["granite_wxc"])
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/eccc_wind_mlu590")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    launcher = [root / "scripts/run_mlu590.sh", "--granite-wxc", "-m"]
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    worker = [
        "evaluation.eccc_wind.worker_MLU590",
        "--start",
        "0",
        "--count",
        "100",
        "--output-dir",
        "/outputs",
    ]
    if args.score_only:
        worker.append("--score-only")
    subprocess.run(launcher + worker, env=env, check=True)
    subprocess.run(
        [
            *launcher,
            "evaluation.eccc_wind.score",
            "--scores",
            "/outputs/scores",
            "--output",
            "/outputs/metrics.json",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
