"""Generate a One-2-3-45 mesh on MetaX C500."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

from tianyi.models.one2345.infer import (
    ELEVATION,
    RECONSTRUCTION,
    REPO,
    REVISION,
    SOURCE,
    reconstruct,
)


def generate(image, output, seed):
    checkpoint = Path(
        snapshot_download(
            REPO,
            revision=REVISION,
            local_files_only=os.getenv("HF_HUB_OFFLINE") == "1",
            allow_patterns=[
                "zero123-xl.ckpt",
                "sam_vit_h_4b8939.pth",
                ELEVATION,
                RECONSTRUCTION,
            ],
        )
    )
    output.mkdir(parents=True, exist_ok=True)
    # Only the Zero123-XL sampler needs the A100 random number sequence.
    subprocess.run(
        [
            sys.executable,
            "-m",
            "tianyi.models.one2345._views",
            image.resolve(),
            output.resolve(),
            str(seed),
            checkpoint,
        ],
        cwd=SOURCE,
        env={**os.environ, "PYTORCH_ENABLE_SAME_RAND_A100": "1"},
        check=True,
    )
    reconstruct(output.resolve(), checkpoint)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    generate(args.image, args.output_dir, args.seed)
