"""Generate NV-Generate-MR-Brain volumes and score IXI 2.5D FID on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.ixi_fid.evaluate import COUNT, ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/nv_generate_mr_brain")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
        "TIANYI_MUXI_PYTHONPATH": (
            "/opt/tianyi/nv-generate:/opt/tianyi/nv-generate/radimagenet:"
            "/opt/tianyi/nv-generate/deps"
        ),
    }
    if not args.score_only:
        launcher = ROOT / "tianyi/platforms/MUXI_C500/nv_generate_mr_brain/run.sh"
        subprocess.run(
            [launcher, "--count", str(COUNT), "--output-dir", "/outputs/generated"],
            env=env,
            check=True,
        )
    subprocess.run(
        [ROOT / "scripts/run_muxic500.sh", "-m", "evaluation.ixi_fid.score"],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
