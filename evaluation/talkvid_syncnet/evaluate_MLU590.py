"""Generate the 15 TalkVid clips on MLU590 and score them with SyncNet."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("soulx_flashhead",))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/soulx_flashhead/talkvid-mlu590"),
    )
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    container = ROOT / "scripts/run_mlu590.sh"
    model = ROOT / "tianyi/platforms/MLU_590/soulx_flashhead/run.sh"
    for command in (
        [container, "--multitalk", "-m", "evaluation.talkvid_syncnet._dataset"],
        [model, "--requests", "/outputs/requests.jsonl"],
        [
            container,
            "--multitalk",
            "-m",
            "evaluation.talkvid_syncnet._score",
            "--source",
            "/opt/tianyi/hdtf-syncnet",
        ],
    ):
        subprocess.run(command, check=True, env=env)


if __name__ == "__main__":
    main()
