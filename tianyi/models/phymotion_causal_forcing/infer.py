"""Run PhyMotion's single-rank Causal Forcing text-to-video inference script."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import hf_hub_download, snapshot_download

AUTHOR = Path("/opt/phymotion")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prompt")
    group.add_argument("--requests", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.requests:
        requests = [json.loads(line) for line in args.requests.read_text().splitlines()]
    elif args.output:
        requests = [vars(args)]
    else:
        parser.error("--prompt requires --output")
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    adapter = snapshot_download(**config["adapter"])
    wan = snapshot_download(**config["wan"])
    base = hf_hub_download(**config["causal"])
    options = [
        item
        for key, value in config["sampling"].items()
        for item in (f"--{key}", str(value))
    ]
    with TemporaryDirectory() as temp:
        cwd = Path(temp)
        (cwd / "wan_models").mkdir()
        (cwd / "wan_models/Wan2.1-T2V-1.3B").symlink_to(wan, target_is_directory=True)
        for index, request in enumerate(requests):
            dest = Path(request["output"]).resolve()
            dest.parent.mkdir(parents=True, exist_ok=True)
            run_dir = cwd / str(index)
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "torch.distributed.run",
                    "--master_addr=127.0.0.1",
                    "--master_port=12355",
                    "--nproc_per_node=1",
                    AUTHOR / "scripts/inference_wan.py",
                    "--base_model",
                    base,
                    "--lora_path",
                    adapter,
                    "--prompt",
                    request["prompt"],
                    "--output_dir",
                    run_dir,
                    *options,
                    "--seed",
                    str(request["seed"]),
                    "--save_videos",
                ],
                cwd=cwd,
                check=True,
            )
            shutil.move(run_dir / "videos/00000.mp4", dest)


if __name__ == "__main__":
    main()
