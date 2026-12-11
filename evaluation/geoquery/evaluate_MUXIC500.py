"""Run the GeoQuery Kitchen evaluation in the shared MetaX C500 image."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/geoquery-muxic500"
    )
    args = parser.parse_args()
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
        "TIANYI_MUXI_PYTHONPATH": (
            "/opt/tianyi/geoquery/src:/opt/tianyi/geoquery:/opt/tianyi/geoquery/python:"
            "/opt/tianyi/da3/src:/opt/tianyi/da3:/opt/tianyi/humo/deps:"
            "/opt/tianyi/stream-diffvsr/deps"
        ),
    }
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.geoquery.evaluate",
            "--output",
            "/outputs",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
