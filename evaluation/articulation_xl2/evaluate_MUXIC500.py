"""Evaluate Make-It-Animatable on the Articulation XL2 meshes on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/articulation_xl2")
    )
    args = parser.parse_args()
    source = "/opt/tianyi/make-it-animatable"
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
        "TIANYI_MUXI_PYTHONPATH": f"{source}:{source}/deps:{source}/puppeteer",
    }
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "--bash",
            "-c",
            "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 exec python3 "
            "-m evaluation.articulation_xl2.evaluate --output-dir /outputs",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
