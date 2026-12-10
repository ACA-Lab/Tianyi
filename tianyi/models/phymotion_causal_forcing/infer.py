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


def main(*, author=AUTHOR):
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
    wan = Path(snapshot_download(**config["wan"]))
    base = hf_hub_download(**config["causal"])
    text_config = Path(hf_hub_download(**config["text_config"]))
    options = [
        item
        for key, value in config["sampling"].items()
        for item in (f"--{key}", str(value))
    ]
    with TemporaryDirectory() as temp:
        cwd = Path(temp)
        wan_root = cwd / "wan_models/Wan2.1-T2V-1.3B"
        tokenizer = Path("google/umt5-xxl")
        (wan_root / tokenizer).mkdir(parents=True)
        for path in wan.iterdir():
            if path.name != "google":
                (wan_root / path.name).symlink_to(path)
        for path in (wan / tokenizer).iterdir():
            if path.name != "config.json":
                (wan_root / tokenizer / path.name).symlink_to(path)
        (wan_root / tokenizer / "config.json").symlink_to(text_config)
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
                    author / "scripts/inference_wan.py",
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
