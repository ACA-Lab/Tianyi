"""Evaluate face identity on MetaX C500 with 100 COCO captions."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from evaluation.coco_face_identity.evaluate import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=(
            "instantid",
            "ip_adapter_faceid",
            "kolors_faceid_plus",
            "photomaker_v1",
            "photomaker_v2",
            "storymaker",
        ),
        required=True,
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model
    launcher = ROOT / "scripts/run_muxic500.sh"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    styles = {
        "ip_adapter_faceid": "faceid",
        "photomaker_v1": "photomaker",
        "photomaker_v2": "photomaker",
    }
    subprocess.run(
        [
            launcher,
            "--cpu",
            "-m",
            "evaluation.coco_face_identity._dataset",
            "--prompt-style",
            styles.get(args.model, args.model),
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
    config = ROOT / "tianyi/models" / args.model / "config.json"
    face_model = json.loads(config.read_text())["face_model"]
    score_options = {
        "instantid": ["--bootstrap-seed", "899", "--native-normalization"],
        "kolors_faceid_plus": ["--bootstrap-seed", "2049"],
        "storymaker": ["--bootstrap-seed", "1686"],
    }.get(args.model, [])
    if args.model != "instantid":
        score_path = f"/opt/tianyi/hunyuanportrait/deps:{score_path}"
    subprocess.run(
        [
            launcher,
            "--cpu",
            "-m",
            "evaluation.coco_face_identity._score",
            face_model,
            *score_options,
        ],
        env={**env, "TIANYI_MUXI_PYTHONPATH": score_path},
        check=True,
    )


if __name__ == "__main__":
    main()
