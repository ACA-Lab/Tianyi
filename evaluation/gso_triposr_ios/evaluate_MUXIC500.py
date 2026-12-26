"""Evaluate TripoSR-iOS on Google Scanned Objects on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("triposr_ios",))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "gso_triposr_ios"
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.gso_triposr_ios.evaluate",
            "--platform",
            "muxic500",
            "--output-dir",
            "/outputs",
        ],
        env={
            **os.environ,
            "TIANYI_OUTPUT_DIR": str(output.resolve()),
            "TIANYI_MUXI_PYTHONPATH": (
                "/opt/tianyi/triposr-ios:/opt/tianyi/clean-fid:/opt/tianyi/lucidfusion/deps"
            ),
        },
        check=True,
    )


if __name__ == "__main__":
    main()
