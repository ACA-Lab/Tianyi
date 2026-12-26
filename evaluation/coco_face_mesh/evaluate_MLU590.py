"""Measure face-mesh F1 on the 11 COCO reference portraits."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluate import ROOT, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["controlnet_mediapipe_face"], required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or Path("outputs/MLU_590") / args.model / "coco_face_mesh"
    output.mkdir(parents=True, exist_ok=True)
    prepare(output)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    inference = ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh"
    subprocess.run(
        [inference, "--requests", "/outputs/requests.jsonl"], check=True, env=env
    )
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--face-mesh-score",
            "-m",
            "evaluation.coco_face_mesh.score",
        ],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()
