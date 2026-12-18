"""Run the four VideoCoF-Bench groups in sequence on MLU590."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def evaluate():
    from evaluation.videocof.evaluate import prepare_requests, score

    root = Path("/outputs")
    videos, requests = prepare_requests()
    edited = root / "videos"
    manifest = root / "requests.json"
    manifest.write_text(json.dumps(requests, indent=2) + "\n")
    for rank in range(4):
        shard = root / f"requests-{rank}.json"
        shard.write_text(json.dumps(requests[rank::4]) + "\n")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "tianyi.platforms.MLU_590.videocof.infer",
                "--requests",
                shard,
                "--output-dir",
                edited,
            ],
            check=True,
        )
    score(root, videos, manifest, edited, "mlu:0", "/opt/tianyi/mapanything/dinov2")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["videocof"])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "bench-mlu590"
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--videocof",
            "-c",
            "from evaluation.videocof.evaluate_MLU590 import evaluate; evaluate()",
        ],
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())},
        check=True,
    )


if __name__ == "__main__":
    main()
