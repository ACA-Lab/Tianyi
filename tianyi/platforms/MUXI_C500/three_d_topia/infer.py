"""Generate a Stage 1 mesh and turntable with 3DTopia on MetaX C500."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch
from clip.clip import _MODELS, _download
from huggingface_hub import hf_hub_download

AUTHOR = Path("/opt/tianyi/3dtopia-stage1")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("diffuse", "render"), required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--prompt")
    inputs.add_argument("--requests", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.requests:
        requests = [json.loads(line) for line in args.requests.read_text().splitlines()]
    else:
        if args.output is None:
            parser.error("--prompt requires --output")
        requests = [vars(args)]

    config = json.loads(Path(__file__).with_name("config.json").read_text())
    cache = Path(torch.hub.get_dir()) / "checkpoints/clip"
    command = [
        sys.executable,
        "-B",
        "sample_stage1.py",
        "--phase",
        args.phase,
        "--ckpt",
        hf_hub_download(**config["checkpoint"]),
        "--clip",
        _download(_MODELS[config["clip"]], str(cache)),
    ]
    for name, value in config["sampling"].items():
        command.extend([f"--{name}", str(value)])

    for row in requests:
        output = Path(row["output"]).resolve()
        subprocess.run(
            [
                *command,
                "--text",
                row["prompt"],
                "--seed",
                str(row["seed"]),
                "--test_folder",
                output,
            ],
            cwd=AUTHOR,
            check=True,
        )
        if args.phase == "render":
            (output / "stage1-latent.npy").unlink()


if __name__ == "__main__":
    main()
