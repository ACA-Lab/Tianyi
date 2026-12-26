"""Generate the 15 LibriSpeech clips and score SyncNet on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = "soulx_flashtalk"
FIXTURES = "evaluation/flashtalk_syncnet/fixtures.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=(MODEL,))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/soulx_flashtalk/syncnet-mlu590"),
    )
    args = parser.parse_args()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    launcher = ROOT / "scripts/run_mlu590.sh"
    runner = ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh"
    for command in (
        [
            launcher,
            "--vbench-cpu",
            "-m",
            "evaluation.wan_s2v_syncnet._dataset",
            "--fixtures",
            FIXTURES,
            "--ffmpeg",
            "/opt/tianyi/ffmpeg42/bin/ffmpeg",
        ],
        [runner, "--requests", "/outputs/requests.jsonl"],
        [
            launcher,
            "--wan-s2v-score",
            "-m",
            "evaluation.wan_s2v_syncnet._score_MLU590",
            "--fixtures",
            FIXTURES,
            "--muxed-audio",
        ],
    ):
        subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    main()
