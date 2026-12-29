"""Score the first official CoInteract demo with nine VBench quality dimensions."""

import argparse
import csv
import hashlib
import os
import subprocess
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]
SOURCE = (
    "https://raw.githubusercontent.com/luoxyhappy/CoInteract/"
    "8858e65e93d68f59c1bbb384720e4ff250b1b978"
)
DEMO_CSV = "examples/demos/demos.csv"
FIXTURES = {
    "examples/demos/audio/000.wav": "3ab8db7e5d5e323cccb9ad03ca60708c88da2c84989432831cee6cc4e12fc836",
    "examples/demos/person_image/000.png": "5da647a3b6dc499d18f4b887e9c71b9d280f993e84003ee319e3153312e40e37",
    "examples/demos/product_image/000.png": "27e9fff3e1a3b4870a4c68cf110795747dedbeef2a732b34e92fd01b4a36868f",
}


def prepare(output, *, score_only):
    with urlopen(f"{SOURCE}/{DEMO_CSV}", timeout=60) as response:
        row = next(csv.DictReader(response.read().decode().splitlines()))
    if not score_only:
        for source, digest in FIXTURES.items():
            with urlopen(f"{SOURCE}/{source}", timeout=60) as response:
                content = response.read()
            if hashlib.sha256(content).hexdigest() != digest:
                raise ValueError(f"Author demo file changed: {source}")
            target = output / source
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
        with (output / "demo.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
    return "\n".join(row[key] for key in ("prompt", "prompt2", "prompt3"))


def main(*, ascend=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "outputs/cointeract/vbench-ascend910b"
            if ascend
            else "outputs/cointeract/vbench"
        ),
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    if ascend:
        models = ROOT / "tianyi/platforms/Ascend_910B"
        env["TIANYI_ASCEND_PYTHONPATH"] = "/opt/vbench:/opt/pixart"
        score = [
            "bash",
            ROOT / "scripts/run_ascend910b.sh",
            "-m",
            "evaluation.vbench_t2v.score_clip_ascend910b",
        ]
    else:
        models = ROOT / "tianyi/models"
        score = [
            ROOT / "scripts/run_a100.sh",
            "a100-cu117-vbench-cpu",
            "python",
            "-m",
            "evaluation.vbench_t2v.score_clip",
        ]
    prompt = prepare(output, score_only=args.score_only)
    if not args.score_only:
        subprocess.run(
            [models / "cointeract/run.sh", "--csv", "/outputs/demo.csv"],
            check=True,
            env=env,
        )
    subprocess.run(
        [
            *score,
            "--video",
            "/outputs/000.mp4",
            "--prompt",
            prompt,
            "--expected-frames",
            "16",
            "--device",
            "cpu",
            "--exclude-dimension",
            "human_action",
            "--output",
            "/outputs/vbench_metrics.json",
        ],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()
