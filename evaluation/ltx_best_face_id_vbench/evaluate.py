"""Generate and score the archived Face ID reference example."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]


def main(*, ascend=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/ltx_best_face_id")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    fixture = json.loads(Path(__file__).with_name("fixture.json").read_text())
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    if ascend:
        models = ROOT / "tianyi/platforms/Ascend_910B"
        env["TIANYI_ASCEND_PYTHONPATH"] = "/opt/vbench:/opt/pixart"
        score = [
            "bash",
            ROOT / "scripts/run_ascend910b.sh",
            "-m",
            "evaluation.vbench_t2v.score_clip_ascend910b",
            "--device",
            "cpu",
        ]
    else:
        models = ROOT / "tianyi/models"
        score = [
            ROOT / "scripts/run_a100.sh",
            "a100-cu117-vbench",
            "python",
            "-m",
            "evaluation.vbench_t2v.score_clip",
        ]
    if not args.score_only:
        with urlopen(fixture["image_url"], timeout=60) as response:
            portrait = response.read()
        if hashlib.sha256(portrait).hexdigest() != fixture["image_sha256"]:
            raise ValueError("The publisher portrait differs from the archived fixture")
        (output / "reference.png").write_bytes(portrait)
        subprocess.run(
            [
                models / "ltx_best_face_id/run.sh",
                "--image",
                "/outputs/reference.png",
                "--prompt",
                fixture["prompt"],
                "--seed",
                str(fixture["seed"]),
                "--output",
                "/outputs/generated.mp4",
            ],
            check=True,
            env=env,
        )
    subprocess.run(
        [
            *score,
            "--video",
            "/outputs/generated.mp4",
            "--prompt",
            fixture["prompt"],
            "--expected-frames",
            str(fixture["frames"]),
            "--framewise-background",
            "--output",
            "/outputs/vbench_metrics.json",
        ],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()
