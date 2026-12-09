"""Run the COCO face identity benchmark on MLU590."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("photomaker_v2",), required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = (args.output_dir or Path("outputs") / args.model).resolve()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    launcher = [ROOT / "scripts/run_mlu590.sh", "--photomaker-v2"]
    runner = ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh"
    config = ROOT / "tianyi/models" / args.model / "config.json"
    pack = json.loads(config.read_text())["face_model"]
    subprocess.run(
        [*launcher, "-m", "evaluation.coco_face_identity._dataset"],
        check=True,
        env=env,
    )
    subprocess.run(
        [runner, "--requests", "/outputs/requests.jsonl"], check=True, env=env
    )
    subprocess.run(
        [*launcher, "-m", "evaluation.coco_face_identity._score", pack],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()
