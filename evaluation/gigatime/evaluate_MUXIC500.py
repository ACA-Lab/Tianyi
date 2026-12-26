"""Evaluate GigaTIME on the author's 50 paired H&E and COMET patches on C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.gigatime.evaluate import ROOT, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/gigatime/muxic500"
    )
    output = parser.parse_args().output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    images = prepare(output)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MUXI_C500/gigatime/run.sh",
            "--image",
            *images,
            "--output-dir",
            "/outputs/predictions",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [ROOT / "scripts/run_muxic500.sh", "--cpu", "-m", "evaluation.gigatime._score"],
        env={**env, "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/gigatime/deps"},
        check=True,
    )


if __name__ == "__main__":
    main()
