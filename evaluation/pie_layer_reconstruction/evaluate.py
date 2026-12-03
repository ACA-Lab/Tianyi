"""Generate and score the 100 PIE-Bench source image reconstructions."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "tianyi/models/qwen_image_layered"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs") / MODEL.name / "pie100_layers",
    )
    output = parser.parse_args().output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    launcher = ROOT / "scripts/run_a100.sh"
    subprocess.run(
        [
            launcher,
            "a100-cu124-parquet19",
            "python",
            "-m",
            "evaluation.pie_layer_reconstruction.prepare",
        ],
        check=True,
        env=env,
    )
    subprocess.run(
        [MODEL / "run.sh", "--requests", "/outputs/requests.jsonl"], check=True, env=env
    )
    subprocess.run(
        [
            launcher,
            "a100-cu124-py310",
            "python",
            "-m",
            "evaluation.pie_layer_reconstruction.score",
        ],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()
