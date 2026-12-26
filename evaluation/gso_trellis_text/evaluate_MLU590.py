"""Evaluate text-generated meshes against two fixed GSO scans on MLU590."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = Path(__file__).with_name("fixtures.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        required=True,
        choices=(
            "trellis_text_base",
            "trellis_text_large",
            "trellis_text_xlarge",
            "meshgpt_preview",
        ),
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "gso-mlu590"
    output.mkdir(parents=True, exist_ok=True)
    fixtures = json.loads(FIXTURES.read_text())
    with (output / "requests.jsonl").open("w") as file:
        for seed, row in enumerate(fixtures, start=42):
            prompt = row["prompt"]
            request = {
                "prompt": prompt,
                "seed": seed,
                "output": f"/outputs/meshes/{prompt}.obj",
            }
            file.write(json.dumps(request) + "\n")
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    model = ROOT / "tianyi/platforms/MLU_590" / args.model
    generate = [model / "run.sh", "--requests", "/outputs/requests.jsonl"]
    if args.model.startswith("trellis_text_"):
        generate.extend(("--steps", "8"))
    subprocess.run(generate, check=True, env=env)
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--trellis-text",
            "-m",
            "evaluation.gso_trellis_text.score_MLU590",
        ],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()
