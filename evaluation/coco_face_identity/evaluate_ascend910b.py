"""Score face identity on 100 COCO captions with Ascend 910B generation."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from evaluation.coco_face_identity.evaluate import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("ip_adapter_faceid",), required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "coco-face-ascend910b"
    config = ROOT / "tianyi/models" / args.model / "config.json"
    pack = json.loads(config.read_text())["face_model"]
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(output.resolve()),
        "TIANYI_ASCEND_PYTHONPATH": "/opt/insightface:/opt/wan:/opt/sd15",
    }
    launcher = ["bash", ROOT / "scripts/run_ascend910b.sh", "-m"]
    subprocess.run(
        [
            *launcher,
            "evaluation.coco_face_identity._dataset",
            "--prompt-style",
            "faceid",
        ],
        env=env,
        check=True,
    )
    runner = ROOT / "tianyi/platforms/Ascend_910B" / args.model / "run.sh"
    subprocess.run(
        [runner, "--requests", "/outputs/requests.jsonl"], env=env, check=True
    )
    subprocess.run(
        [*launcher, "evaluation.coco_face_identity._score", pack], env=env, check=True
    )


if __name__ == "__main__":
    main()
