"""Generate 15 Lynx videos and score reference identity on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["lynx_full"], required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/lynx_identity")
    )
    args = parser.parse_args()
    pair = os.environ.get("MLU_CARDS", "0,1")
    devices = pair.split(",")
    if (
        len(devices) != 2
        or len(set(devices)) != 2
        or not all(card.isdecimal() for card in devices)
    ):
        parser.error("MLU_CARDS must contain two distinct card indices")

    output = args.output_dir.resolve()
    helper = ROOT / "scripts/run_mlu590.sh"
    launcher = ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output), "MLU_CARDS": devices[0]}
    subprocess.run(
        [helper, "--vbench-i2v-cpu", "-m", "evaluation.lynx_identity.prepare"],
        env=env,
        check=True,
    )
    for split, cards in (("single", devices[0]), ("dual", pair)):
        subprocess.run(
            [launcher, "--requests", f"/outputs/{split}.jsonl"],
            env={**env, "MLU_CARDS": cards},
            check=True,
        )
    subprocess.run(
        [helper, "--lynx-full", "-m", "evaluation.lynx_identity._score_MLU590"],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
