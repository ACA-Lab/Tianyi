"""Evaluate TRELLIS.2 GGUF Q4 on one registered GSO scan on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/trellis2_gguf_q4/gso1"
    )
    output = parser.parse_args().output_dir
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.gso_trellis2_gguf.evaluate",
            "--output-dir",
            "/outputs",
        ],
        env={
            **os.environ,
            "TIANYI_OUTPUT_DIR": str(output.resolve()),
            "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/trellis-cpp/deps",
        },
        check=True,
    )


if __name__ == "__main__":
    main()
