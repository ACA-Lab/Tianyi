"""Measure the native LHM-1B reconstruction on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.hsrd_appearance.evaluate import FIXTURE, ROOT

MODELS = ROOT / "tianyi/platforms/MUXI_C500"
RUN = ROOT / "scripts/run_muxic500.sh"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["lhm_1b", "lhm_1b_hf"], default="lhm_1b")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = (
        args.output_dir or ROOT / "outputs" / args.model
    ).resolve() / "hsrd-appearance"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    subprocess.run(
        [RUN, "--cpu", "-m", "evaluation.hsrd_appearance._dataset"],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            MODELS / args.model / "run.sh",
            "--image",
            FIXTURE,
            "--seed",
            "42",
            "--output",
            "/outputs/canonical.ply",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            RUN,
            "--bash",
            "-c",
            'export LHM_SOURCE=/hf/tianyi/lhm/LHM PYTHONHASHSEED=42 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1; exec python3 -m "$@"',
            "_",
            "evaluation.hsrd_appearance._score",
            "--ply",
            "/outputs/canonical.ply",
            "--output",
            "/outputs",
        ],
        env={
            **env,
            "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/lhm/deps:/hf/tianyi/lhm/LHM",
            "TIANYI_MUXI_OMP_NUM_THREADS": "1",
        },
        check=True,
    )


if __name__ == "__main__":
    main()
