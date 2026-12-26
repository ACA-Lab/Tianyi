"""Evaluate ZenCtrl subject retrieval on the 30 GSO objects."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


PROMPT = (
    "A clean studio product photograph of the same object from the reference image, "
    "centered on a pure white background with soft even lighting, no additional objects."
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["zenctrl"], required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    output = args.output_dir or ROOT / "outputs/MLU_590" / args.model / "zenctrl_gso30"
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    benchmark = [
        ROOT / "scripts/run_mlu590.sh",
        "--ominicontrol-eval",
        "-m",
        "evaluation.ominicontrol_gso30.evaluate",
    ]
    inference = ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh"
    subprocess.run(
        [*benchmark, "prepare", "--work-dir", "/outputs"], check=True, env=env
    )
    requests = []
    for shard in (0, 1):
        requests.extend(json.loads((output / f"requests_{shard}.json").read_text()))
    for request in requests:
        request["prompt"] = PROMPT
    (output / "requests.json").write_text(json.dumps(requests))
    subprocess.run(
        [inference, "--requests", "/outputs/requests.json"], check=True, env=env
    )
    subprocess.run([*benchmark, "score", "--work-dir", "/outputs"], check=True, env=env)


if __name__ == "__main__":
    main()
