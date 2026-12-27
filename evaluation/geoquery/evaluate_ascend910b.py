"""Evaluate GeoQuery on 35 held-out Kitchen views with one Ascend 910B."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GEOQUERY = "/opt/tianyi/geoquery"


def evaluate():
    from evaluation.geoquery.evaluate import main
    from tianyi.platforms.Ascend_910B.device import use_fp32

    use_fp32()
    # Only the SD-Turbo trainer needs the older Transformers and Diffusers.
    os.environ["PYTHONPATH"] = (
        f"{GEOQUERY}/train:{GEOQUERY}/src:{GEOQUERY}:{GEOQUERY}/python:/opt/tianyi/wam:/workspace"
    )
    main(device="npu", geometry_python=sys.executable)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/geoquery/ascend910b"
    )
    args = parser.parse_args()
    subprocess.run(
        [
            ROOT / "scripts/run_ascend910b.sh",
            "-c",
            "from evaluation.geoquery.evaluate_ascend910b import evaluate; evaluate()",
            "--output",
            "/outputs",
        ],
        env={
            **os.environ,
            "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
            "TIANYI_ASCEND_PYTHONPATH": f"{GEOQUERY}/python:/opt/tianyi/wam:/opt/tianyi/da3/src:/opt/tianyi/da3",
        },
        check=True,
    )
