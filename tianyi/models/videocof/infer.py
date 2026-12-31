"""Edit a video with VideoCoF and the FusionX acceleration LoRA."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download, snapshot_download


def main(*, workers=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path)
    source.add_argument("--requests", type=Path, help="VideoCoF JSON request list")
    parser.add_argument("--prompt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.video and args.prompt is None:
        parser.error("--video requires --prompt")

    config = json.loads(Path(__file__).with_name("config.json").read_text())
    model = snapshot_download(**config["base"])
    videocof = hf_hub_download(**config["videocof"])
    lora = hf_hub_download(**config["fusionx"])
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc-per-node",
        str(workers or (torch.cuda.device_count() if args.requests else 1)),
        "fast_infer.py",
        "--model_name",
        model,
        "--videocof_path",
        videocof,
        "--enable_acceleration_lora",
        "--acceleration_lora_path",
        lora,
        "--source_frames",
        str(config["source_frames"]),
        "--num_frames",
        str(config["num_frames"]),
        "--reasoning_frames",
        str(config["reasoning_frames"]),
        "--repeat_rope",
        "--seed",
        str(args.seed),
        "--output_dir",
        str(args.output_dir.resolve()),
    ]
    if args.requests:
        cmd.extend(["--test_json", str(args.requests.resolve())])
    else:
        cmd.extend(["--video_path", str(args.video.resolve()), "--prompt", args.prompt])
    subprocess.run(cmd, cwd=os.environ["VIDEOCOF_SOURCE"], check=True)


if __name__ == "__main__":
    main()
