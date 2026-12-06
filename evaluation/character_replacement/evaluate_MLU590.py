"""Generate and score the 50 paired character replacements on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONTAINER = ROOT / "scripts/run_mlu590.sh"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", choices=("qwen_monochrome_charachange",), required=True
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    base = args.output_dir or Path("outputs") / args.model
    output = base / "character-replacement50-mlu590"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    launcher = ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh"
    subprocess.run(
        [CONTAINER, "-m", "evaluation.character_replacement._benchmark", "50"],
        env=env,
        check=True,
    )
    subprocess.run(
        [launcher, "--requests", "/outputs/requests.jsonl"], env=env, check=True
    )
    subprocess.run(
        [CONTAINER, "--imgedit-fa2", "-m", "evaluation.imgedit._judge_MLU590"],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
