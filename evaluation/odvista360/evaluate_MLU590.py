"""Generate and score all 20 ODVista360 test panoramas on MLU590."""

import argparse
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from inputs import download_dataset, video_ids

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["cubecomposer"], required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/cubecomposer"))
    args = parser.parse_args()
    cards = os.environ.get("MLU_CARDS", os.environ.get("MLU_CARD", "0")).split(",")
    ids = video_ids()
    if (
        not all(card.isdecimal() for card in cards)
        or len(set(map(int, cards))) != len(cards)
        or len(cards) > len(ids)
    ):
        parser.error("MLU_CARDS must list distinct device numbers, e.g. 0,1")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    download_dataset(output, ids)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    runner = ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh"

    def generate(i):
        subprocess.run(
            [
                runner,
                "--data-root",
                "/outputs/dataset",
                "--output-dir",
                "/outputs/generated",
                "--shard",
                str(i),
                "--shards",
                str(len(cards)),
            ],
            env={**env, "MLU_CARD": cards[i]},
            check=True,
        )

    with ThreadPoolExecutor(len(cards)) as pool:
        list(pool.map(generate, range(len(cards))))
    for metric in ("reference", "vbench"):
        subprocess.run(
            [
                ROOT / "scripts/run_mlu590.sh",
                "--odvista360",
                "-m",
                "evaluation.odvista360.score_MLU590",
                metric,
            ],
            env={**env, "MLU_CARD": cards[0]},
            check=True,
        )


if __name__ == "__main__":
    main()
