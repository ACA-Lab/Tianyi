"""Reconstruct a textured mesh with TRELLIS.2 GGUF Q4."""

import argparse
import json
import subprocess
from pathlib import Path

from huggingface_hub import snapshot_download


def reconstruct(image, output, seed, *, backend_args=(), env=None):
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    weights = Path(snapshot_download(**config["checkpoint"])) / "q4"
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "/opt/tianyi/trellis-cpp/trellis-cli",
            image,
            output,
            "--models",
            weights,
            "--gpu",
            "0",
            "--res",
            str(config["resolution"]),
            "--tex-res",
            str(config["texture_resolution"]),
            "--steps",
            str(config["steps"]),
            "--seed",
            str(seed),
            "--webp",
            "off",
            "--require-gpu",
            *backend_args,
        ],
        env=env,
        check=True,
    )


def main(run=reconstruct):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run(args.image, args.output, args.seed)


if __name__ == "__main__":
    main()
