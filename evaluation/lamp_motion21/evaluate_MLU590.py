"""Score the 21 LAMP camera motion prompts on MLU590."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["lamp_qwen25_vl"], required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs/MLU_590" / args.model / "lamp_motion21"
    output.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--lamp",
            "-m",
            "evaluation.lamp_motion21.score_MLU590",
        ],
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())},
        check=True,
    )
    print(json.loads((output / "metrics.json").read_text())["value"])


if __name__ == "__main__":
    main()
