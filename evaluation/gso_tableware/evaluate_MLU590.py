"""Reconstruct and score the GSO tableware mesh with MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

RUNTIMES = {
    "openlrm_obj_base": "--openlrm",
    "openlrm_obj_small": "--openlrm",
    "openlrm_obj_large": "--openlrm",
    "openlrm_mix_large": "--openlrm",
    "hunyuan3d_2_shape": "--hunyuan3d2",
    "hunyuan3d_21_shape": "--hunyuan3d21",
}
ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        required=True,
        choices=RUNTIMES,
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    default = ROOT / "outputs" / args.model / "gso_tableware-mlu590"
    output = (args.output_dir or default).resolve()
    output.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            RUNTIMES[args.model],
            "-c",
            'from evaluation.gso_tableware.score import main; main("platforms.MLU_590")',
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(output)},
        check=True,
    )


if __name__ == "__main__":
    main()
