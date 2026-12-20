"""Reconstruct and score the eight Rocketbox avatars with UP2You on MLU590."""

import argparse
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from protocol import SAMPLES

ROOT = Path(__file__).resolve().parents[2]
INFER = ROOT / "tianyi/platforms/MLU_590/up2you/run.sh"


def generate(card, samples, env):
    for identity, _ in samples:
        subprocess.run(
            [
                INFER,
                "--input-dir",
                f"/outputs/views/{identity}",
                "--output-dir",
                f"/outputs/generated/{identity}",
            ],
            env={**env, "MLU_CARD": card},
            check=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["up2you"], default="up2you")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/rocketbox_up2you_mlu590")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    launcher = [ROOT / "scripts/run_mlu590.sh", "--up2you-score", "-m"]
    prepare = [*launcher, "evaluation.rocketbox_up2you.prepare"]
    if args.score_only:
        prepare.append("--mesh-only")
    subprocess.run(prepare, env=env, check=True)
    if not args.score_only:
        cards = env.get("MLU_CARDS", env.get("MLU_CARD", "0")).split(",")
        with ThreadPoolExecutor(max_workers=len(cards)) as pool:
            jobs = [
                pool.submit(generate, card, SAMPLES[i :: len(cards)], env)
                for i, card in enumerate(cards)
            ]
            for job in jobs:
                job.result()
    subprocess.run(
        [*launcher, "evaluation.rocketbox_up2you.score"], env=env, check=True
    )


if __name__ == "__main__":
    main()
