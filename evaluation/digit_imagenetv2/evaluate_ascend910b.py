"""Generate DiGIT images on Ascend and score the ImageNetV2 split on CPU."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.digit_imagenetv2.evaluate import ROOT, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/digit_imagenetv2_910b")
    )
    output = parser.parse_args().output_dir.resolve()
    prepare(output)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    subprocess.run(
        [
            ROOT / "tianyi/platforms/Ascend_910B/digit/run.sh",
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
            ROOT / "scripts/run_ascend910b.sh",
            "-c",
            "from evaluation.digit_imagenetv2.score import main; main('cpu')",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
