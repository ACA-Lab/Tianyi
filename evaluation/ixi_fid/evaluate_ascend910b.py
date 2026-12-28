"""Generate T1 volumes on Ascend 910B and compute 2.5D FID against IXI."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.ixi_fid.evaluate import COUNT, ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", required=True, choices=["nv_generate_mr", "nv_generate_mr_brain"]
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    output = args.output_dir or ROOT / "outputs" / args.model / "ixi_fid_ascend910b"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    if not args.score_only:
        runner = ROOT / "tianyi/platforms/Ascend_910B" / args.model / "run.sh"
        subprocess.run(
            [runner, "--count", str(COUNT), "--output-dir", "/outputs/generated"],
            env=env,
            check=True,
        )

    source = "/opt/tianyi/nv-generate"
    env["TIANYI_ASCEND_PYTHONPATH"] = f"{source}:{source}/radimagenet"
    subprocess.run(
        ["bash", ROOT / "scripts/run_ascend910b.sh", "-m", "evaluation.ixi_fid.score"],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
