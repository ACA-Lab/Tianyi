"""Generate synthetic structural brain MRI volumes with WaveDiT Base."""

import argparse
import subprocess
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

SOURCE = Path("/opt/tianyi/wavedit")


def main(*, device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--age", type=float, default=45.0)
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    checkpoint = hf_hub_download(
        "danesed/WaveDiT",
        "WaveDiT-Base.pth",
        revision="649c3523991c9b560c7a0281d795ae1a852de0eb",
    )
    subprocess.run(
        [
            sys.executable,
            SOURCE / "scripts/generate.py",
            checkpoint,
            args.output_dir.resolve(),
            "--num-flow-steps",
            "10",
            "--sampler",
            "heun",
            "--save-size",
            "182",
            "218",
            "182",
            "--seed",
            str(args.seed),
            "--device",
            device,
            "specific",
            "--conditions",
            f"age={args.age}",
            "--num-samples",
            str(args.num_samples),
        ],
        cwd=SOURCE,
        check=True,
    )


if __name__ == "__main__":
    main()
