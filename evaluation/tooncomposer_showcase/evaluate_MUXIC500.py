"""Evaluate the three ToonComposer showcase clips on MetaX C500."""

import subprocess
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[2]
    work = Path("/outputs/tooncomposer")
    evaluate = [
        root / "scripts/run_muxic500.sh",
        "--cpu",
        "evaluation/tooncomposer_showcase/evaluate.py",
    ]
    run = root / "tianyi/platforms/MUXI_C500/tooncomposer/run.sh"
    subprocess.run([*evaluate, "prepare", "--work-dir", work], check=True)
    subprocess.run([run, "--requests", work / "requests.json"], check=True)
    subprocess.run([*evaluate, "score", "--work-dir", work], check=True)


if __name__ == "__main__":
    main()
