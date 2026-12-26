"""Run the COCO face identity benchmark on MLU590."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVALUATION = {
    "photomaker_v1": ("photomaker", []),
    "photomaker_v2": ("photomaker", []),
    "instantid": ("instantid", ["--bootstrap-seed", "899", "--native-normalization"]),
    "kolors_faceid_plus": ("kolors_faceid_plus", ["--bootstrap-seed", "2049"]),
    "storymaker": ("storymaker", ["--bootstrap-seed", "1686"]),
    "ip_adapter_faceid": ("faceid", ["--native-normalization"]),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=EVALUATION, required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = (args.output_dir or Path("outputs") / args.model).resolve()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    model = ROOT / "tianyi/platforms/MLU_590" / args.model
    launcher = [ROOT / "scripts/run_mlu590.sh", f"--{args.model.replace('_', '-')}"]
    runner = model / "run.sh"
    config = (
        model / "config.json"
        if args.model == "instantid"
        else (ROOT / "tianyi/models" / args.model / "config.json")
    )
    pack = json.loads(config.read_text())["face_model"]
    prompt_style, score_options = EVALUATION[args.model]
    subprocess.run(
        [
            *launcher,
            "-m",
            "evaluation.coco_face_identity._dataset",
            "--prompt-style",
            prompt_style,
        ],
        check=True,
        env=env,
    )
    subprocess.run(
        [runner, "--requests", "/outputs/requests.jsonl"], check=True, env=env
    )
    subprocess.run(
        [*launcher, "-m", "evaluation.coco_face_identity._score", pack, *score_options],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()
