"""Generate NV-Generate-MR volumes and score IXI 2.5D FID on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.ixi_fid.evaluate import COUNT, ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=("nv_generate_mr", "nv_generate_mr_brain"),
        default="nv_generate_mr_brain",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    output = args.output_dir or Path("outputs") / args.model
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(output.resolve()),
        "TIANYI_MUXI_PYTHONPATH": (
            "/opt/tianyi/nv-generate:/opt/tianyi/nv-generate/radimagenet:"
            "/opt/tianyi/nv-generate/deps"
        ),
    }
    if not args.score_only:
        launcher = ROOT / "tianyi/platforms/MUXI_C500" / args.model / "run.sh"
        subprocess.run(
            [launcher, "--count", str(COUNT), "--output-dir", "/outputs/generated"],
            env=env,
            check=True,
        )
    subprocess.run(
        [ROOT / "scripts/run_muxic500.sh", "-m", "evaluation.ixi_fid.score"],
        env={**env, "TIANYI_MUXI_OMP_NUM_THREADS": "1"},
        check=True,
    )


if __name__ == "__main__":
    main()
