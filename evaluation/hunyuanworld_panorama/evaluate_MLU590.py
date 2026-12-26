"""Generate the fixed panorama and measure its CLIP text alignment."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("hunyuanworld_panorama",))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/hunyuanworld_panorama")
    )
    args = parser.parse_args()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    subprocess.run(
        [ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh"],
        check=True,
        env=env,
    )
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--hunyuanworld-clip",
            "-m",
            "evaluation.hunyuanworld_panorama.evaluate",
        ],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()
