"""Score face identity on 100 COCO captions with Ascend 910B generation."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from evaluation.coco_face_identity.evaluate import ROOT, generate_shards

MODEL_OPTIONS = {
    "storymaker": ("storymaker", "1686"),
    "instantid": ("instantid", "899"),
    "ip_adapter_faceid": ("faceid", "2042"),
    "kolors_faceid_plus": ("kolors_faceid_plus", "2049"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_OPTIONS, required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "coco-face-ascend910b"
    config = ROOT / "tianyi/models" / args.model / "config.json"
    prompt_style, bootstrap_seed = MODEL_OPTIONS[args.model]
    pack = json.loads(config.read_text())["face_model"]
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(output.resolve()),
        "TIANYI_ASCEND_PYTHONPATH": "/opt/insightface:/opt/wan:/opt/sd15",
    }
    cpu_env = {**env, "NPU_ID": env.get("NPU_ID", "0").split(",")[0]}
    launcher = ["bash", ROOT / "scripts/run_ascend910b.sh", "-m"]
    subprocess.run(
        [
            *launcher,
            "evaluation.coco_face_identity._dataset",
            "--prompt-style",
            prompt_style,
        ],
        env=cpu_env,
        check=True,
    )
    runner = ROOT / "tianyi/platforms/Ascend_910B" / args.model / "run.sh"
    generate_shards(runner, output, env, device_key="NPU_ID")
    score_options = ["--native-normalization"] if args.model == "instantid" else []
    subprocess.run(
        [
            *launcher,
            "evaluation.coco_face_identity._score",
            pack,
            "--bootstrap-seed",
            bootstrap_seed,
            *score_options,
        ],
        env=cpu_env,
        check=True,
    )


if __name__ == "__main__":
    main()
