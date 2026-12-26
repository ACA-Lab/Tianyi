"""Render the frozen GSO scenes on MetaX C500 and score against paired Cycles images."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/renderformer"))
    args = parser.parse_args()
    env = {
        **os.environ,
        "TIANYI_ASSET_DIR": str(args.reference_root.resolve()),
        "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
    }
    scenes = [f"/assets/prepared/{index:04d}.h5" for index in range(100)]
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MUXI_C500/renderformer/run.sh",
            "--scene",
            *scenes,
            "--output-dir",
            "/outputs/predictions",
        ],
        check=True,
        env=env,
    )
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "--cpu",
            "-m",
            "evaluation.renderformer_hdr._score",
            "--references",
            "/assets/reference",
            "--predictions",
            "/outputs/predictions",
            "--output",
            "/outputs/metrics",
        ],
        check=True,
        env={**env, "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/clean-fid"},
    )


if __name__ == "__main__":
    main()
