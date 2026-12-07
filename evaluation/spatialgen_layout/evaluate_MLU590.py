"""Run the SpatialGen layout PSNR evaluation on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = "flux_1_layout_controlnet"
OUTPUT = Path("/outputs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=(MODEL,), required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / MODEL)
    output = parser.parse_args().output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    scorer = [
        ROOT / "scripts/run_mlu590.sh",
        "--flux-layout",
        "-m",
        "evaluation.spatialgen_layout.score",
    ]
    model = ROOT / "tianyi/platforms/MLU_590" / MODEL / "run.sh"
    subprocess.run([*scorer, "prepare", OUTPUT], env=env, check=True)
    subprocess.run(
        [
            model,
            "--layout",
            OUTPUT / "layout.jpg",
            "--prompt",
            "A modern furnished living room.",
            "--seed",
            "42",
            "--output",
            OUTPUT / "generated.png",
        ],
        env=env,
        check=True,
    )
    subprocess.run([*scorer, "score", OUTPUT], env=env, check=True)


if __name__ == "__main__":
    main()
