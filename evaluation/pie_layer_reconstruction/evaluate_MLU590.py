"""Reconstruct and score the 100 PIE-Bench source images on MLU590."""

import argparse
import os
import subprocess
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "tianyi/platforms/MLU_590/qwen_image_layered"
CPU = (ROOT / "scripts/run_mlu590.sh", "--pie-layers-cpu")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=[MODEL.name], default=MODEL.name)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs") / MODEL.name / "pie100_layers_mlu590",
    )
    output = parser.parse_args().output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    run = partial(
        subprocess.run, check=True, env={**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    )
    run([*CPU, "-m", "evaluation.pie_layer_reconstruction.prepare"])
    run([MODEL / "run.sh", "--requests", "/outputs/requests.jsonl"])
    run([*CPU, "-m", "evaluation.pie_layer_reconstruction.score"])


if __name__ == "__main__":
    main()
