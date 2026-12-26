"""Generate portraits on MLU590 and score the frozen Wikimedia reference set."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        required=True,
        choices=("ncsnpp_ffhq_256", "neon_edm_ffhq", "r3gan_ffhq256", "r3gan_ffhq64"),
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    model = Path("tianyi/platforms/MLU_590") / args.model
    config = Path("tianyi/models") / args.model / "config.json"
    options = json.loads((ROOT / config).read_text())["evaluation"]
    output = (
        args.output_dir
        or Path("outputs") / args.model / "commons_event_portraits_mlu590"
    )
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    subprocess.run(
        [
            ROOT / model / "run.sh",
            "--seed",
            "42",
            "--count",
            str(options.get("generated_count", 100)),
            "--output-dir",
            "/outputs/generated",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--clean-fid-portraits",
            "-m",
            "evaluation.commons_event_portraits._score",
            config,
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
