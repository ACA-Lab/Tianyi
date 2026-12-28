"""Evaluate SDXL depth conditioning on the 15 synthetic scenes."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.synthetic_depth.evaluate import ADAPTER, CONTROLNET, ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=(ADAPTER, CONTROLNET), default=CONTROLNET)
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Prepare conditions only (ControlNet requires A100)",
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = (
        args.output_dir
        or Path("outputs/Ascend_910B") / args.model / "synthetic_depth15"
    ).resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    launcher = ["bash", ROOT / "scripts/run_ascend910b.sh", "-m"]
    if args.model == ADAPTER:
        subprocess.run(
            [*launcher, "evaluation.synthetic_depth.prepare"], env=env, check=True
        )
    elif args.prepare_only:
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
    if args.prepare_only:
        return
    if not (output / "requests.jsonl").is_file():
        parser.error(
            f"Missing requests.jsonl in {output}. Run --prepare-only on A100 first."
        )
    inference = ROOT / "tianyi/platforms/Ascend_910B" / args.model / "run.sh"
    subprocess.run(
        [inference, "--requests", "/outputs/requests.jsonl"], env=env, check=True
    )
    env["TIANYI_ASCEND_PYTHONPATH"] = "/opt/flux:/opt/sd1:/opt/sd15"
    score = [*launcher, "evaluation.synthetic_depth.score_ascend910b"]
    if args.model == ADAPTER:
        score.append("--authored")
    subprocess.run(score, env=env, check=True)


if __name__ == "__main__":
    main()
