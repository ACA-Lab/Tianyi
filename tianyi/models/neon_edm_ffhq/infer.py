"""Generate 64 × 64 FFHQ images with the author’s Neon EDM sampler."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download


def main(*, torchrun=True, generate=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    sampling = config["sampling"]
    checkpoint = hf_hub_download(**config["checkpoint"])
    if generate is not None:
        generate(checkpoint, args.output_dir, args.seed, args.count, **sampling)
        return
    sampler = Path(os.environ["TIANYI_NEON_SOURCE"]) / "generate.py"
    launcher = ["-m", "torch.distributed.run", "--standalone", "--nproc-per-node=1"]
    subprocess.run(
        [
            sys.executable,
            *(launcher if torchrun else []),
            sampler,
            "--network",
            checkpoint,
            "--outdir",
            str(args.output_dir.resolve()),
            "--seeds",
            f"{args.seed}-{args.seed + args.count - 1}",
            "--batch",
            str(sampling["batch_size"]),
            "--steps",
            str(sampling["steps"]),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
