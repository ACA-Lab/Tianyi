"""Generate and score the 100 COCO lineart conditions on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.coco_pidinet_lineart.evaluate import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", required=True, choices=["promeai_flux_lineart_controlnet"]
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--reuse-conditions",
        action="store_true",
        help="Use the conditions and requests prepared by the A100 evaluation.",
    )
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "coco_pidinet100"
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    detector_env = {
        **env,
        "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/pidinet:/opt/tianyi/wam",
    }
    benchmark = [
        ROOT / "scripts/run_muxic500.sh",
        "-m",
        "evaluation.coco_pidinet_lineart._benchmark",
    ]
    if not args.reuse_conditions:
        subprocess.run([*benchmark, "prepare"], check=True, env=detector_env)
    launcher = ROOT / "tianyi/platforms/MUXI_C500" / args.model / "run.sh"
    subprocess.run(
        [launcher, "--requests", "/outputs/requests.jsonl"], check=True, env=env
    )
    subprocess.run([*benchmark, "score"], check=True, env=detector_env)


if __name__ == "__main__":
    main()
