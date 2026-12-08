"""Evaluate CraftsMan on the frozen GSO objects with MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/craftsman/gso_muxic500")
    )
    args = parser.parse_args()
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "--bash",
            "-c",
            'TMPDIR=/outputs exec python3 -B "$@"',
            "python3",
            "-m",
            "evaluation.gso_craftsman.evaluate",
            "--output-dir",
            "/outputs",
        ],
        env={
            **os.environ,
            "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
            "TIANYI_MUXI_PYTHONPATH": (
                "/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/craftsman:/opt/tianyi/craftsman/deps:"
                "/opt/tianyi/diffusers-0.36:/opt/tianyi/transformers-4.51:"
                "/opt/tianyi/clean-fid:/opt/tianyi/mvsplat/deps:"
                "/opt/tianyi/openlrm/deps:/opt/tianyi/hairfastgan/deps"
            ),
        },
        check=True,
    )


if __name__ == "__main__":
    main()
