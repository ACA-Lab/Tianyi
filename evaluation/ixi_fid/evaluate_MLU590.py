"""Generate and score T1 volumes against the IXI reference cohort on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
COUNT = 100


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", required=True, choices=("nv_generate_mr", "nv_generate_mr_brain")
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    output = (
        args.output_dir or Path("outputs") / args.model / "ixi-fid-mlu590"
    ).resolve()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    if not args.score_only:
        runner = ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh"
        subprocess.run(
            [runner, "--count", str(COUNT), "--output-dir", "/outputs/generated"],
            env=env,
            check=True,
        )
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--nv-generate",
            "-m",
            "evaluation.ixi_fid.score_MLU590",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
