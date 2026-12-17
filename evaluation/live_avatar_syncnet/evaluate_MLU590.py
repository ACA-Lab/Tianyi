"""Evaluate Live-Avatar on the seven StreamEval cases with MLU590 SyncNet."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluate import OUTPUT, prepare, score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["live_avatar"], required=True)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    if args.score_only:
        from tianyi.platforms.MLU_590.precision import set_precision

        set_precision()
        score(OUTPUT, device="mlu:0")
        return

    root = Path(__file__).resolve().parents[2]
    output = Path(os.environ.get("TIANYI_OUTPUT_DIR", root / "outputs")) / OUTPUT.name
    output.mkdir(parents=True, exist_ok=True)
    prepare(output)
    subprocess.run(
        [
            root / "tianyi/platforms/MLU_590" / args.model / "run.sh",
            "--requests",
            OUTPUT / "requests.json",
            "--output-dir",
            OUTPUT,
        ],
        check=True,
    )
    card = os.environ.get("MLU_CARDS", "0,1,2,3").split(",")[0]
    subprocess.run(
        [
            root / "scripts/run_mlu590.sh",
            "--live-avatar-score",
            "evaluation/live_avatar_syncnet/evaluate_MLU590.py",
            "--model",
            args.model,
            "--score-only",
        ],
        env={**os.environ, "MLU_CARD": card},
        check=True,
    )


if __name__ == "__main__":
    main()
