"""Evaluate MIDI-3D on the registered GSO object with MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/midi_3d/gso_muxic500")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            *(["--cpu"] if args.score_only else []),
            "-m",
            "evaluation.midi_gso.evaluate",
            "--output-dir",
            "/outputs",
            *(["--score-only"] if args.score_only else []),
        ],
        env={
            **os.environ,
            "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
            "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/midi-3d:/opt/tianyi/midi-3d/deps",
            "PYTORCH_ENABLE_SAME_RAND_A100": "1",
        },
        check=True,
    )


if __name__ == "__main__":
    main()
