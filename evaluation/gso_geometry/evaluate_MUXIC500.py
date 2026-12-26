"""Evaluate 3DTopia-XL on the five GSO objects with MetaX C500."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", choices=("threedtopia_xl",), default="threedtopia_xl"
    )
    parser.add_argument(
        "--output-dir", type=Path, help="Parent directory for inputs, meshes and scores"
    )
    args = parser.parse_args()
    output = (
        (args.output_dir or Path("outputs") / args.model) / "gso5-muxic500"
    ).resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    env["TIANYI_MUXI_PYTHONPATH"] = "/opt/tianyi/3dtopia-xl"
    runner = ROOT / "scripts/run_muxic500.sh"
    subprocess.run(
        [
            runner,
            "--cpu",
            "--bash",
            "-c",
            "HOME=/hf python3 -m evaluation.gso_geometry._dataset",
        ],
        env=env,
        check=True,
    )
    fixtures = json.loads(Path(__file__).with_name("fixtures.json").read_text())
    for position, fixture in enumerate(fixtures):
        name = fixture["object_id"]
        seed = 42 + position
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500" / args.model / "run.sh",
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
    subprocess.run(
        [runner, "--cpu", "-m", "evaluation.gso_geometry._score"], env=env, check=True
    )


if __name__ == "__main__":
    main()
