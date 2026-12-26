"""Score Make-It-Animatable on ten Articulation XL2 meshes with one MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("make_it_animatable",))
    args = parser.parse_args()
    output = ROOT / "outputs" / args.model / "articulation_xl2-mlu590"
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--make-it-animatable",
            "-m",
            "evaluation.articulation_xl2._run_MLU590",
            "--output-dir",
            "/outputs",
        ],
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(output)},
        check=True,
    )


if __name__ == "__main__":
    main()
