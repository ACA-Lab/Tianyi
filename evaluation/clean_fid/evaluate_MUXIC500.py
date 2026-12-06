"""Evaluate MetaX C500 generation with the frozen Clean-FID references."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from evaluation.clean_fid.evaluate import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("shoe_generator",))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    output = args.output_dir or ROOT / "outputs" / args.model / "clean_fid_muxic500"
    config = Path("tianyi/models") / args.model / "config.json"
    protocol = json.loads((ROOT / config).read_text())["evaluation"]
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    if not args.score_only:
        launcher = ROOT / "tianyi/platforms/MUXI_C500" / args.model / "run.sh"
        subprocess.run(
            [
                launcher,
                "--seed",
                "42",
                "--count",
                str(protocol.get("generated_count", 100)),
                "--output-dir",
                "/outputs/generated",
            ],
            env=env,
            check=True,
        )
    env["TIANYI_MUXI_PYTHONPATH"] = (
        "/opt/tianyi/clean-fid:/opt/tianyi/wam:/opt/tianyi/vbench-runtime/lib/python3.10/site-packages"
    )
    subprocess.run(
        [ROOT / "scripts/run_muxic500.sh", "-m", "evaluation.clean_fid._score", config],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
