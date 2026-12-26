"""Render three font references, generate their atlases on MLU590 and score the glyphs."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["ref2font_v3"], default="ref2font_v3")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "atlas-mlu590"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    runner = ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh"
    evaluator = [
        ROOT / "scripts/run_mlu590.sh",
        "--ref2font-cpu",
        "-m",
        "evaluation.ref2font_atlas.evaluate",
    ]
    subprocess.run(
        [*evaluator, "prepare", "--work-dir", "/outputs"], env=env, check=True
    )
    subprocess.run(
        [runner, "--requests", "/outputs/requests.jsonl"], env=env, check=True
    )
    subprocess.run([*evaluator, "score", "--work-dir", "/outputs"], env=env, check=True)


if __name__ == "__main__":
    main()
