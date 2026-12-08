"""Generate and score five VFusion3D GSO meshes on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", choices=("vfusion3d", "jade_vfusion3d"), required=True
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/gso_vfusion"))
    args = parser.parse_args()
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--" + args.model.replace("_", "-"),
            "-c",
            "from evaluation.gso_vfusion.score import main; "
            "main(model_package='tianyi.platforms.MLU_590')",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())},
        check=True,
    )


if __name__ == "__main__":
    main()
