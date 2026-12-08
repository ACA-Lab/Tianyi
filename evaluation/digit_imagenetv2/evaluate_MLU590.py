"""Generate and score the 1,000-image DiGIT split on MLU590."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    sys.path.insert(0, str(ROOT))
    from evaluation.digit_imagenetv2.evaluate import prepare

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("digit",))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/digit-mlu590"))
    output = parser.parse_args().output_dir.resolve()
    prepare(output)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MLU_590/digit/run.sh",
            "--input-dir",
            "/outputs/input",
            "--output-dir",
            "/outputs/generated",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--pool3-fid",
            "-m",
            "evaluation.digit_imagenetv2._score_mlu590",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
