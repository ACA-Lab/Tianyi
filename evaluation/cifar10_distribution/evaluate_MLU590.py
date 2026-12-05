"""Evaluate Energy Matching on the CIFAR-10 test split with MLU590."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from evaluate import ROOT, SAMPLE_COUNT, SHARD_COUNT


def evaluate(model, cards, output):
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    run_model = ROOT / "tianyi/platforms/MLU_590" / model / "run.sh"
    shard_size = SAMPLE_COUNT // SHARD_COUNT
    jobs = [
        subprocess.Popen(
            [
                run_model,
                "--start",
                str(index * shard_size),
                "--count",
                str(shard_size),
                "--output-dir",
                "/outputs/generated",
            ],
            env={**env, "MLU_CARD": card},
        )
        for index, card in enumerate(cards)
    ]
    exit_codes = [job.wait() for job in jobs]
    if any(exit_codes):
        raise SystemExit(f"CIFAR-10 generation failed (exit codes {exit_codes})")

    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--energy-matching",
            "-c",
            (
                "import torch_mlu; from evaluation.cifar10_distribution._score import main;"
                " main(device='mlu:0', kid_device='cpu')"
            ),
        ],
        env={**env, "MLU_CARD": cards[0]},
        check=True,
    )
    return json.loads((output / "metrics.json").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["energy_matching_cifar10"])
    parser.add_argument("--cards", default=os.environ.get("MLU_CARDS", "0,1,2,3"))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    cards = args.cards.split(",")
    if (
        len(cards) != SHARD_COUNT
        or len(set(cards)) != SHARD_COUNT
        or not all(card.isascii() and card.isdecimal() for card in cards)
    ):
        parser.error("--cards requires four distinct, comma-separated MLU device IDs")
    output = args.output_dir or ROOT / "outputs" / args.model / "cifar10-mlu590"
    print(json.dumps(evaluate(args.model, cards, output), indent=2))


if __name__ == "__main__":
    main()
