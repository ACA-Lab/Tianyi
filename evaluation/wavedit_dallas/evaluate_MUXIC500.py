"""Compare 100 WaveDiT volumes on MetaX C500 with the Dallas reference cohort."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.wavedit_dallas.evaluate import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/wavedit/dallas_muxic500"
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    runner = ROOT / "scripts/run_muxic500.sh"
    wavedit = "/opt/tianyi/wavedit"
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
        "TIANYI_MUXI_PYTHONPATH": f"{wavedit}/deps:{wavedit}/medicalnet",
    }
    if not args.score_only:
        subprocess.run(
            [
                runner,
                "--cpu",
                "--bash",
                "-c",
                "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=4 exec python3 -B -m evaluation.wavedit_dallas.prepare",
            ],
            env=env,
            check=True,
        )
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500/wavedit/run.sh",
                "--output-dir",
                "/outputs/generated",
                "--age",
                "45",
                "--num-samples",
                "100",
            ],
            env=env,
            check=True,
        )
    subprocess.run(
        [runner, "-m", "evaluation.wavedit_dallas.score"], env=env, check=True
    )


if __name__ == "__main__":
    main()
