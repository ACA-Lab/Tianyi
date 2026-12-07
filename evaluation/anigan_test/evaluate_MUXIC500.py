"""Generate and score 1,000 C500 anime faces against the AniGAN testA split."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.anigan_test.evaluate import ROOT, SHARD_SIZE, SHARDS

MODEL = "fewshot_anime_face_ddpm"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    output = args.output_dir or ROOT / "outputs" / MODEL / "anigan_test_muxic500"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    if not args.score_only:
        launcher = ROOT / "tianyi/platforms/MUXI_C500" / MODEL / "run.sh"
        for index in range(SHARDS):
            subprocess.run(
                [
                    launcher,
                    "--seed",
                    str(42 + index * SHARD_SIZE),
                    "--count",
                    str(SHARD_SIZE),
                    "--output-dir",
                    f"/outputs/generated/{index}",
                ],
                env=env,
                check=True,
            )
    env["TIANYI_MUXI_PYTHONPATH"] = (
        "/opt/tianyi/hairfastgan/deps:/opt/tianyi/michelangelo/deps:/opt/tianyi/clean-fid"
    )
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "--cpu",
            "-m",
            "evaluation.anigan_test.score_full",
            "--device",
            "cpu",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
