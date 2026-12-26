"""Evaluate StdGEN on the eight Broadside avatars with MetaX C500."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from evaluation.stdgen_broadside.evaluate import MANIFEST, ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/stdgen_broadside/muxic500")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
        "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/stdgen/deps",
    }
    cpu = [ROOT / "scripts/run_muxic500.sh", "--cpu", "-m"]
    if not args.score_only:
        subprocess.run(
            [*cpu, "evaluation.stdgen_broadside.fixture"], env=env, check=True
        )
        for row in json.loads(MANIFEST.read_text()):
            name = row["name"]
            subprocess.run(
                [
                    ROOT / "tianyi/platforms/MUXI_C500/stdgen/run.sh",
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
