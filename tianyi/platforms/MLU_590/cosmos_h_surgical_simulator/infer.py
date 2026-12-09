"""Generate action-conditioned Cosmos-H video on MLU590."""

import argparse
import json
import os
import runpy
import sys
from pathlib import Path

import mediapy
import torch
import torch_mlu  # noqa: F401
from huggingface_hub import hf_hub_download, snapshot_download

CONFIG = Path(__file__).with_name("config.json")
ENTRY = "cosmos_predict2._src.predict2.action.inference.inference_open_h"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--episodes", required=True, help="Comma-separated episode IDs")
    parser.add_argument("--output-dir", type=Path, default=Path("/outputs"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    config = json.loads(CONFIG.read_text())
    checkpoint = hf_hub_download(**config["checkpoint"])
    os.environ["TIANYI_COSMOS_REASON1"] = snapshot_download(**config["reason1"])
    os.environ["TIANYI_COSMOS_VAE"] = hf_hub_download(**config["vae"])
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    torch.mlu.set_device(0)
    mediapy.set_ffmpeg("/opt/tianyi/ffmpeg42/bin/ffmpeg")
    sys.argv = [
        ENTRY,
        "--experiment",
        config["experiment"],
        "--ckpt_path",
        checkpoint,
        "--dataset_path",
        str(args.dataset.resolve()),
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
        str(args.output_dir.resolve()),
        "--save_comparison",
    ]
    runpy.run_module(ENTRY, run_name="__main__")


if __name__ == "__main__":
    main()
