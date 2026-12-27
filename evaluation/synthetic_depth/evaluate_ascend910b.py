"""Evaluate SDXL ZoeDepth ControlNet on the 15 synthetic scenes."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.synthetic_depth.evaluate import CONTROLNET, ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Render and annotate the scenes on A100",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/Ascend_910B") / CONTROLNET / "synthetic_depth15",
    )
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    if args.prepare_only:
        subprocess.run(
            [
                ROOT / "scripts/run_a100.sh",
                "a100-cu124-zoedepth",
                "python",
                "-m",
                "evaluation.synthetic_depth.prepare_zoe",
            ],
            env=env,
            check=True,
        )
        return
    if not (output / "requests.jsonl").is_file():
        parser.error(
            f"Missing requests.jsonl in {output}. Run --prepare-only on A100 first."
        )
    inference = ROOT / "tianyi/platforms/Ascend_910B" / CONTROLNET / "run.sh"
    subprocess.run(
        [inference, "--requests", "/outputs/requests.jsonl"], env=env, check=True
    )
    env["TIANYI_ASCEND_PYTHONPATH"] = "/opt/flux:/opt/sd1:/opt/sd15"
    subprocess.run(
        [
            "bash",
            ROOT / "scripts/run_ascend910b.sh",
            "-m",
            "evaluation.synthetic_depth.score_ascend910b",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
