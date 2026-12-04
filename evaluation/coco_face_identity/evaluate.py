"""Generate 100 reference-conditioned images and score face identity on CPU."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=("photomaker_v1", "photomaker_v2", "ip_adapter_faceid"),
        default="photomaker_v2",
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = (args.output_dir or Path("outputs") / args.model).resolve()
    model = ROOT / "tianyi/models" / args.model
    face_model = json.loads((model / "config.json").read_text())["face_model"]
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    launcher = ROOT / "scripts/run_a100.sh"
    runner = model / "run.sh"
    prompt_style = "faceid" if args.model == "ip_adapter_faceid" else "photomaker"
    subprocess.run(
        [
            launcher,
            "a100-cu124-py310-cpu",
            "python",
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
        [
            launcher,
            "a100-cu124-liveportrait-score",
            "python",
            "-m",
            "evaluation.coco_face_identity._score",
            face_model,
        ],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()
