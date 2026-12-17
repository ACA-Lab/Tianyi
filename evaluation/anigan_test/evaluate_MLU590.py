"""Generate and score anime faces on AniGAN testA with MLU590."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SUBSET_MODELS = ("huggan_stylegan_animeface512", "ruwwww_waifu_diffusion")


def evaluate_subset(launcher, env):
    subprocess.run(
        [
            launcher,
            "--seed",
            "42",
            "--count",
            "100",
            "--output-dir",
            "/outputs/generated",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--anigan-stylegan-score",
            "-c",
            "from tianyi.platforms.MLU_590.precision import set_precision; "
            "from evaluation.anigan_test._score import main; set_precision(); main('mlu:0')",
        ],
        env=env,
        check=True,
    )


def main():
    sys.path.insert(0, str(ROOT))
    from evaluation.anigan_test.evaluate import SHARD_SIZE, SHARDS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", required=True, choices=("fewshot_anime_face_ddpm", *SUBSET_MODELS)
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "anigan-test-mlu590"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    launcher = ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh"
    if args.model in SUBSET_MODELS:
        evaluate_subset(launcher, env)
        return
    for shard in range(SHARDS):
        subprocess.run(
            [
                launcher,
                "--seed",
                str(42 + shard * SHARD_SIZE),
                "--count",
                str(SHARD_SIZE),
                "--output-dir",
                f"/outputs/generated/{shard}",
            ],
            env=env,
            check=True,
        )
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--pool3-fid",
            "-c",
            "import torch; from tianyi.platforms.MLU_590.precision import set_precision; "
            "from evaluation.anigan_test.score_full import main; "
            "set_precision(); torch.set_num_threads(4); main('mlu:0', 'cpu')",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
