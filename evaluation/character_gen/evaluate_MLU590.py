"""Evaluate CharacterGen on the OpenGameArt mesh used by the A100 run."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["character_gen"])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "geometry-mlu590"
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--character-gen",
            "-m",
            "evaluation.character_gen._score_mlu590",
        ],
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())},
        check=True,
    )


if __name__ == "__main__":
    main()
