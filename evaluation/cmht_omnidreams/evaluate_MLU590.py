"""Generate and score 15 OmniDreams clips from the CMHT Ludus inputs."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROMPT = (
    "Driving scene from a front-facing car camera. Urban environment with roads, vehicles, "
    "pedestrians, traffic signs, and buildings. Clear visibility, realistic lighting, "
    "photorealistic quality. High resolution dashcam footage of city driving."
)
INPUT_SHA256 = "0af34e9b91b59f0e58e15822105611274bbad91517f8dbdc64fcb3ecafdc89e1"


def prepare_requests(output):
    rows = []
    digest = hashlib.sha256()
    for index in range(15):
        fixture = Path("inputs") / f"{index:02d}"
        image = fixture / "initial_rgb.png"
        conditions = fixture / "condition"
        for path in [
            image,
            *(conditions / f"condition_{i:03d}.png" for i in range(29)),
        ]:
            digest.update(hashlib.sha256((output / path).read_bytes()).digest())
        rows.append(
            {
                "image": f"/outputs/{image}",
                "condition": f"/outputs/{conditions}",
                "prompt": PROMPT,
                "seed": 42 + index,
                "output": f"/outputs/videos/{index:02d}.mp4",
            }
        )
    if digest.hexdigest() != INPUT_SHA256:
        raise ValueError("CMHT inputs differ from the 15 Ludus windows")
    (output / "requests.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["omnidreams"])
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/omnidreams/cmht15-mlu590")
    )
    args = parser.parse_args()
    prepare_requests(args.output_dir)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    inference = ROOT / "tianyi/platforms/MLU_590/omnidreams/run.sh"
    subprocess.run(
        [inference, "--requests", "/outputs/requests.jsonl"], env=env, check=True
    )

    # Use the same Torch 2.0.1 bicubic resize as the A100 evaluator.
    subprocess.run(
        [
            ROOT / "scripts/run_a100.sh",
            "a100-cu117-vbench-cpu",
            "python",
            "-m",
            "evaluation.cmht_omnidreams._prepare_MLU590",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--vbench-i2v-disable-custom-tf32",
            "-m",
            "evaluation.cmht_omnidreams._score_MLU590",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
