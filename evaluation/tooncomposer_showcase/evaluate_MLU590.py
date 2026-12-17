"""Evaluate the three ToonComposer showcase clips on MLU590."""

import argparse
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["tooncomposer"])
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    work = Path("/outputs") / args.model
    evaluate = [
        root / "scripts/run_mlu590.sh",
        "--tooncomposer",
        "evaluation/tooncomposer_showcase/evaluate.py",
    ]
    launcher = root / "tianyi/platforms/MLU_590" / args.model / "run.sh"
    subprocess.run([*evaluate, "prepare", "--work-dir", work], check=True)
    subprocess.run([launcher, "--requests", work / "requests.json"], check=True)
    subprocess.run([*evaluate, "score", "--work-dir", work], check=True)


if __name__ == "__main__":
    main()
