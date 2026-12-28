"""Evaluate PhysX meshes on the GSO fire engine with one Ascend 910B."""

import argparse
import os
import subprocess

from evaluation.ascend910b import ROOT

MODELS = ("physx_anything", "physx_omni")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "physx_gso-ascend910b"
    source = args.model.replace("_", "-")
    subprocess.run(
        [
            "bash",
            ROOT / "scripts/run_ascend910b.sh",
            "-c",
            "from evaluation.physx_gso.evaluate import main; "
            "main('tianyi.platforms.Ascend_910B')",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env={
            **os.environ,
            "TIANYI_OUTPUT_DIR": os.path.abspath(output),
            "TIANYI_ASCEND_PYTHONPATH": f"/opt/tianyi/{source}",
        },
        check=True,
    )


if __name__ == "__main__":
    main()
