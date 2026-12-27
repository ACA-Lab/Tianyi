"""Evaluate MIDI-3D on the GSO fire engine with Ascend 910B."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.ascend910b import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("midi_3d",))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "gso-ascend910b"
    command = [
        ROOT / "scripts/run_ascend910b.sh",
        "-c",
        "from evaluation.midi_gso.evaluate import main; "
        "from tianyi.platforms.Ascend_910B.midi_3d.infer import reconstruct; "
        "main(reconstruct)",
        "--output-dir",
        "/outputs",
    ]
    if args.score_only:
        command.append("--score-only")
    subprocess.run(
        command,
        env={
            **os.environ,
            "TIANYI_OUTPUT_DIR": str(output.resolve()),
            "TIANYI_ASCEND_PYTHONPATH": "/opt/tianyi/midi-3d:/opt/sd1:/opt/sd15:/opt/tianyi/imm:/opt/peft017",
        },
        check=True,
    )


if __name__ == "__main__":
    main()
