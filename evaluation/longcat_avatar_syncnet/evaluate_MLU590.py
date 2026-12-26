"""Generate the 15 LibriSpeech portrait clips and score their lip sync on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = "longcat_avatar_dmd_merged"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=(MODEL,))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "syncnet-mlu590"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    container = ROOT / "scripts/run_mlu590.sh"
    fixtures = Path(__file__).with_name("fixtures.json").relative_to(ROOT)
    model = ROOT / "tianyi/platforms/MLU_590" / args.model
    for command in (
        [
            container,
            "--longcat-avatar-data",
            "-m",
            "evaluation.wan_s2v_syncnet._dataset",
            "--fixtures",
            fixtures,
        ],
        [model / "run.sh", "--requests", "/outputs/requests.jsonl"],
        [
            container,
            "--longcat-avatar-score",
            "-m",
            "evaluation.longcat_avatar_syncnet._score",
        ],
    ):
        subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    main()
