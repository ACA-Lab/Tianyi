"""Simplify and score the frozen GSO mesh with MeshAnything V2 on MLU590."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = "meshanything_v2"


def main():
    sys.path.insert(0, str(ROOT))
    from evaluation.gso_reference_mesh import fetch_reference
    from evaluation.meshanything_v2_gso.evaluate import REFERENCE_SHA256, REFERENCE_URL

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=(MODEL,))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = (args.output_dir or ROOT / "outputs" / MODEL / "gso-mlu590").resolve()
    output.mkdir(parents=True, exist_ok=True)
    fetch_reference(output / "reference.obj", REFERENCE_URL, REFERENCE_SHA256)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MLU_590" / MODEL / "run.sh",
            "--input",
            "/outputs/reference.obj",
            "--output",
            "/outputs/generated.obj",
        ],
        check=True,
        env=env,
    )
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--meshanything-v2",
            "-m",
            "evaluation.meshanything_v2_gso.score",
        ],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()
