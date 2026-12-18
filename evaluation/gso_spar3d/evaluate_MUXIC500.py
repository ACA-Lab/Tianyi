"""Reconstruct and score the registered GSO tableware object on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = "/opt/tianyi/stable-point-aware-3d"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/gso_spar3d")
    output = parser.parse_args().output_dir
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.gso_spar3d.evaluate",
            "--output-dir",
            "/outputs",
        ],
        env={
            **os.environ,
            "TIANYI_OUTPUT_DIR": str(output.resolve()),
            "TIANYI_MUXI_PYTHONPATH": (
                f"{MODEL}:{MODEL}/deps:/opt/tianyi/stable-fast-3d/deps:/opt/tianyi/lbm/deps"
            ),
            "PYTORCH_ENABLE_SAME_RAND_A100": "1",
            "MACA_MPS_MODE": "1",
            "PYTORCH_CONFIG_STREAM_POOLS": "1,1,1",
        },
        check=True,
    )


if __name__ == "__main__":
    main()
