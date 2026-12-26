"""Evaluate C500 samples against the frozen Wikimedia portrait crops."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from evaluation.clean_fid.evaluate import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=("ncsnpp_ffhq_256", "neon_edm_ffhq", "r3gan_ffhq64", "r3gan_ffhq256"),
        default="r3gan_ffhq64",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model
    config = Path("tianyi/models") / args.model / "config.json"
    options = json.loads((ROOT / config).read_text())["evaluation"]
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    if not args.score_only:
        launcher = ROOT / "tianyi/platforms/MUXI_C500" / args.model / "run.sh"
        subprocess.run(
            [
                launcher,
                "--count",
                str(options.get("generated_count", 100)),
                "--seed",
                "42",
                "--output-dir",
                "/outputs/generated",
            ],
            env=env,
            check=True,
        )
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "--cpu",
            "-m",
            "evaluation.commons_event_portraits._score",
            config,
        ],
        env={**env, "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/clean-fid:/opt/tianyi/wam"},
        check=True,
    )


if __name__ == "__main__":
    main()
