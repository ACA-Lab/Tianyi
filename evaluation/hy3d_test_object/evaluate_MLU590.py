"""Evaluate a mesh on the HY3D-Bench test object with MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROFILES = {
    "direct3d_s2": "--direct3d-s2",
    "hunyuan3d_2mini_turbo": "--hunyuan3d2",
    "hunyuan3d_2mv": "--hunyuan3d2",
    "hy3d_bench_2048": "--hy3d-bench",
    "manifold": "--trellis-image-flash",
    "michelangelo": "--michelangelo",
    "partcrafter": "--partcrafter",
    "trellis_image_large": "--trellis-image-large",
    "trellis_normal": "--trellis-image-flash",
    "triposg": "--triposg",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=PROFILES)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    default = ROOT / "outputs" / args.model / "hy3d-test-object-mlu590"
    output = (args.output_dir or default).resolve()
    output.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            PROFILES[args.model],
            "-c",
            "from evaluation.hy3d_test_object.score import main; "
            'main("tianyi.platforms.MLU_590")',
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
