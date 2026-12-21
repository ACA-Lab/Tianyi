"""Generate and score C500 anime faces against the frozen AniGAN testA subsets."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.anigan_test.evaluate import ROOT, SHARD_SIZE, SHARDS

DDPM = "fewshot_anime_face_ddpm"
STYLEGAN = "huggan_stylegan_animeface512"
WAIFU = "ruwwww_waifu_diffusion"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=(DDPM, STYLEGAN, WAIFU), default=DDPM)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    output = args.output_dir or ROOT / "outputs" / args.model / "anigan_test_muxic500"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    launcher = ROOT / "tianyi/platforms/MUXI_C500" / args.model / "run.sh"
    if args.model in (STYLEGAN, WAIFU):
        if not args.score_only:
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
        env["TIANYI_MUXI_PYTHONPATH"] = "/opt/tianyi/clean-fid:/opt/tianyi/wam"
        subprocess.run(
            [
                ROOT / "scripts/run_muxic500.sh",
                "--cpu",
                "-m",
                "evaluation.anigan_test._score",
                Path("tianyi/models") / STYLEGAN / "config.json"
                if args.model == STYLEGAN
                else launcher.with_name("config.json").relative_to(ROOT),
            ],
            env=env,
            check=True,
        )
        return

    if not args.score_only:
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
