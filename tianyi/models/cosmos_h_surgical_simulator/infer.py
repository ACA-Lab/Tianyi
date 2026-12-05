"""Generate action-conditioned video from Open-H CMR episodes."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

SOURCE = Path("/opt/tianyi/cosmos-h-surgical")
ENTRY = "cosmos_predict2._src.predict2.action.inference.inference_open_h"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, required=True, help="Open-H LeRobot procedure directory"
    )
    parser.add_argument("--episodes", required=True, help="Comma-separated episode IDs")
    parser.add_argument("--output-dir", type=Path, default=Path("/outputs"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    checkpoint = hf_hub_download(**config["checkpoint"])
    subprocess.run(
        [
            sys.executable,
            "-m",
            ENTRY,
            "--experiment",
            config["experiment"],
            "--ckpt_path",
            checkpoint,
            "--dataset_path",
            args.dataset.resolve(),
            "--embodiment",
            config["embodiment"],
            "--data_split",
            config["split"],
            "--episode_ids",
            args.episodes,
            "--save_fps",
            str(config["fps"]),
            "--max_chunks",
            str(config["max_chunks"]),
            "--seed",
            str(args.seed),
            "--save_root",
            args.output_dir.resolve(),
            "--save_comparison",
        ],
        cwd=SOURCE,
        check=True,
    )


if __name__ == "__main__":
    main()
