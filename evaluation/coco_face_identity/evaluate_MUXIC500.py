"""Evaluate face identity on MetaX C500 with 100 COCO captions."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.coco_face_identity.evaluate import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", choices=("instantid", "kolors_faceid_plus"), required=True
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model
    launcher = ROOT / "scripts/run_muxic500.sh"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    subprocess.run(
        [
            launcher,
            "--cpu",
            "-m",
            "evaluation.coco_face_identity._dataset",
            "--prompt-style",
            args.model,
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MUXI_C500" / args.model / "run.sh",
            "--requests",
            "/outputs/requests.jsonl",
        ],
        env=env,
        check=True,
    )
    score_path = "/opt/tianyi/insightface:/opt/tianyi/da3:/opt/tianyi/hairfastgan/deps"
    if args.model == "kolors_faceid_plus":
        score_path = f"/opt/tianyi/hunyuanportrait/deps:{score_path}"
        score_options = ["--bootstrap-seed", "2049"]
    else:
        score_options = ["--bootstrap-seed", "899", "--native-normalization"]
    subprocess.run(
        [
            launcher,
            "--cpu",
            "-m",
            "evaluation.coco_face_identity._score",
            "antelopev2",
            *score_options,
        ],
        env={**env, "TIANYI_MUXI_PYTHONPATH": score_path},
        check=True,
    )


if __name__ == "__main__":
    main()
