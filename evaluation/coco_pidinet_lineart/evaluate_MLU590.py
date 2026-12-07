"""Generate from the frozen COCO line maps and score them on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = "promeai_flux_lineart_controlnet"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=(MODEL,), required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs") / MODEL / "coco_pidinet100"
    )
    output = parser.parse_args().output_dir.resolve()
    if not (output / "conditions").is_dir():
        parser.error(
            "Prepare conditions on A100 with evaluation/coco_pidinet_lineart/evaluate.py "
            "--prepare-only and copy the conditions directory here."
        )
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    benchmark = [
        ROOT / "scripts/run_mlu590.sh",
        "--controlnet-pidinet",
        "-m",
        "evaluation.coco_pidinet_lineart._benchmark",
    ]
    subprocess.run([*benchmark, "use-frozen"], check=True, env=env)
    model = ROOT / "tianyi/platforms/MLU_590" / MODEL / "run.sh"
    subprocess.run(
        [model, "--requests", "/outputs/requests.jsonl"], check=True, env=env
    )
    subprocess.run([*benchmark, "score", "--device", "mlu:0"], check=True, env=env)


if __name__ == "__main__":
    main()
