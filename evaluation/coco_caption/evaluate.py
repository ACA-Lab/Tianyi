"""Generate captions for the 25 COCO val2014 images and score them."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main(*, ascend=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path)
    phases = parser.add_mutually_exclusive_group()
    phases.add_argument("--generate-only", action="store_true")
    phases.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    name = "coco_caption25-ascend910b" if ascend else "coco_caption25"
    output = (args.output_dir or ROOT / "outputs" / args.model / name).resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    if ascend:
        models = ROOT / "tianyi/platforms/Ascend_910B"
        env["TIANYI_ASCEND_PYTHONPATH"] = "/opt/tianyi/coco-caption"
        launcher = [ROOT / "scripts/run_ascend910b.sh"]
    else:
        models = ROOT / "tianyi/models"
        launcher = [ROOT / "scripts/run_a100.sh", "a100-cu124-coco-caption", "python"]
    benchmark = [*launcher, "-m", "evaluation.coco_caption._benchmark"]
    if not args.score_only:
        subprocess.run([*benchmark, "prepare"], env=env, check=True)
        subprocess.run(
            [
                models / args.model / "run.sh",
                "--requests",
                "/outputs/requests.jsonl",
            ],
            env=env,
            check=True,
        )
    if args.generate_only:
        return
    subprocess.run([*benchmark, "score"], env=env, check=True)


if __name__ == "__main__":
    main()
