"""Generate the frozen eight Broadside meshes and score their surfaces."""

import argparse
import json
import os
import subprocess
from pathlib import Path

MANIFEST = Path(__file__).with_name("fixtures.json")

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/stdgen_broadside")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    cpu = [ROOT / "scripts/run_a100.sh", "a100-cu124-stdgen-cpu", "python", "-m"]
    if not args.score_only:
        subprocess.run(
            [*cpu, "evaluation.stdgen_broadside.fixture"], env=env, check=True
        )
        for row in json.loads(MANIFEST.read_text()):
            name = row["name"]
            subprocess.run(
                [
                    ROOT / "tianyi/models/stdgen/run.sh",
                    "--image",
                    f"/outputs/fixtures/{name}/front.png",
                    "--output-dir",
                    f"/outputs/generated/{name}",
                    "--seed",
                    str(row["seed"]),
                ],
                env=env,
                check=True,
            )
    subprocess.run([*cpu, "evaluation.stdgen_broadside.score"], env=env, check=True)


if __name__ == "__main__":
    main()
