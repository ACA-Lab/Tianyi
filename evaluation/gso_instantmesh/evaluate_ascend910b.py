"""Evaluate InstantMesh on ten GSO objects with Ascend 910B."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.ascend910b import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("instantmesh",))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "gso-ascend910b"
    command = [
        ROOT / "scripts/run_ascend910b.sh",
        "-c",
        "from evaluation.gso_instantmesh.evaluate import main; "
        "from tianyi.platforms.Ascend_910B.instantmesh.infer import run; "
        "run(main)",
        "--output-dir",
        "/outputs",
    ]
    subprocess.run(
        command,
        env={
            **os.environ,
            "TIANYI_OUTPUT_DIR": str(output.resolve()),
            "TIANYI_ASCEND_PYTHONPATH": "/opt/tianyi/instantmesh:/opt/sd1:/opt/sd15:/opt/tianyi/imm:/opt/peft017",
        },
        check=True,
    )


if __name__ == "__main__":
    main()
