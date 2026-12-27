"""Generate and score the frozen 100-window DAVIS colorization benchmark."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main(*, ascend=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/ltx23_colorizer/davis"
    )
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}

    if ascend:
        models = ROOT / "tianyi/platforms/Ascend_910B"
        env["TIANYI_ASCEND_PYTHONPATH"] = "/opt/ComfyUI:/opt/comfy:/opt/wan"
        prepare = score = ["bash", ROOT / "scripts/run_ascend910b.sh"]
    else:
        models = ROOT / "tianyi/models"
        runner = ROOT / "scripts/run_a100.sh"
        prepare = [runner, "a100-cu124-davis-colorizer", "python"]
        score = [runner, "a100-cu124-py310", "python"]

    subprocess.run(
        [*prepare, "-m", "evaluation.davis_colorizer.prepare"], check=True, env=env
    )
    subprocess.run(
        [models / "ltx23_colorizer/run.sh", "--requests", "/outputs/requests.jsonl"],
        check=True,
        env=env,
    )
    subprocess.run(
        [*score, "-m", "evaluation.davis_colorizer.score"], check=True, env=env
    )


if __name__ == "__main__":
    main()
