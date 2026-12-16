"""Evaluate face identity on MetaX C500 with 100 COCO captions."""

import argparse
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
            "storymaker",
        ),
        required=True,
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model
    launcher = ROOT / "scripts/run_muxic500.sh"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    styles = {"ip_adapter_faceid": "faceid", "photomaker_v1": "photomaker"}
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
    face_model, bootstrap_seed = {
        "instantid": ("antelopev2", "899"),
        "ip_adapter_faceid": ("antelopev2", "2042"),
        "kolors_faceid_plus": ("antelopev2", "2049"),
        "photomaker_v1": ("buffalo_l", "2042"),
        "storymaker": ("buffalo_l", "1686"),
    }[args.model]
    score_options = ["--bootstrap-seed", bootstrap_seed]
    if args.model in ("instantid", "ip_adapter_faceid"):
        score_options.append("--native-normalization")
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
