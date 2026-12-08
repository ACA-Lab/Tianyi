"""Generate and score the two published ImageDream SDXL examples."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = Path(__file__).with_name("fixtures.json")


def prepare(output):
    fixtures = json.loads(FIXTURES.read_text())
    hub = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    dataset = f"{hub}/datasets/{fixtures['dataset']}/resolve/{fixtures['revision']}"
    inputs = output / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    requests = []
    for position, case in enumerate(fixtures["cases"]):
        name = f"{position:02d}.png"
        path = inputs / name
        if (
            not path.exists()
            or hashlib.sha256(path.read_bytes()).hexdigest() != case["sha256"]
        ):
            with urlopen(f"{dataset}/{quote(case['member'])}", timeout=60) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != case["sha256"]:
                raise ValueError(f"Unexpected input content: {case['member']}")
            path.write_bytes(data)
        requests.append(
            {
                "image": f"/outputs/inputs/{name}",
                "output_dir": f"/outputs/views/{position:02d}",
                "seed": case["seed"],
                "prompt": case["prompt"],
            }
        )
    (output / "requests.json").write_text(json.dumps(requests, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=("multi_view_diffusion", "imagedream"),
        default="multi_view_diffusion",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = (
        args.output_dir or ROOT / "outputs" / args.model / "imagedream_sdxl"
    ).resolve()
    prepare(output)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    if not args.score_only:
        subprocess.run(
            [
                ROOT / "tianyi/models" / args.model / "run.sh",
                "--requests",
                "/outputs/requests.json",
            ],
            env=env,
            check=True,
        )
    score_cpu = args.model == "multi_view_diffusion"
    command = [
        ROOT / "scripts/run_a100.sh",
        "a100-cu124-py310-cpu" if score_cpu else "a100-cu124-py310",
        "python",
        "-m",
        "evaluation.imagedream_sdxl.score",
    ]
    command.extend(["--device", "cpu"] if score_cpu else ["--composited"])
    subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    main()
