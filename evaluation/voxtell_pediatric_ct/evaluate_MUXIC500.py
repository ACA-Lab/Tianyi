"""Evaluate VoxTell on the fixed Pediatric-CT-SEG case on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/voxtell_pediatric_ct")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
        "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/voxtell-dicom:/opt/tianyi/voxtell",
    }
    cpu = [ROOT / "scripts/run_muxic500.sh", "--cpu", "-m"]
    subprocess.run(
        [*cpu, "evaluation.voxtell_pediatric_ct.prepare"], env=env, check=True
    )
    if not args.score_only:
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500/voxtell/run.sh",
                "--input",
                "/outputs/case/ct.nii.gz",
                "--output-dir",
                "/outputs/predictions",
                "--labels",
                "liver",
                "right kidney",
                "--seed",
                "42",
            ],
            env=env,
            check=True,
        )
    subprocess.run([*cpu, "evaluation.voxtell_pediatric_ct.score"], env=env, check=True)


if __name__ == "__main__":
    main()
