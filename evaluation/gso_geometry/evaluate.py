"""Prepare all five GSO inputs, generate one mesh per object, and score the predictions."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main(argv=None, *, container=None, models=None, suffix=""):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", default="threedtopia_xl", help="Single-image-to-GLB model directory"
    )
    parser.add_argument(
        "--output-dir", type=Path, help="Parent directory for inputs, meshes and scores"
    )
    args = parser.parse_args(argv)
    output = (
        (args.output_dir or Path("outputs") / args.model) / f"gso5{suffix}"
    ).resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    python = container or [
        ROOT / "scripts/run_a100.sh",
        "a100-cu124-3dtopia",
        "python",
        "-m",
    ]
    subprocess.run([*python, "evaluation.gso_geometry._dataset"], env=env, check=True)
    fixtures = json.loads(Path(__file__).with_name("fixtures.json").read_text())
    models = models or ROOT / "tianyi/models"
    for position, fixture in enumerate(fixtures):
        name = fixture["object_id"]
        seed = 42 + position
        subprocess.run(
            [
                models / args.model / "run.sh",
                "--image",
                f"/outputs/inputs/{name}.png",
                "--seed",
                str(seed),
                "--output",
                f"/outputs/meshes/{name}_seed{seed}.glb",
            ],
            env=env,
            check=True,
        )
    subprocess.run([*python, "evaluation.gso_geometry._score"], env=env, check=True)


if __name__ == "__main__":
    main()
