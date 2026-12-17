"""Generate 10,000 ARPG images on C500 and score ImageNetV2 FID and KID."""

import argparse
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from evaluation.arpg_imagenetv2.evaluate import COUNT, ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/arpg_imagenetv2_muxic500")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve())}
    if not args.score_only:
        devices = env.pop("MUXI_RENDER_DEVICES", env.get("MUXI_RENDER_DEVICE", ""))
        if not devices:
            parser.error("Set MUXI_RENDER_DEVICE or MUXI_RENDER_DEVICES for generation")
        nodes = devices.split(",")
        launcher = ROOT / "tianyi/platforms/MUXI_C500/arpg/run.sh"
        with ThreadPoolExecutor(max_workers=len(nodes)) as pool:
            jobs = [
                pool.submit(
                    subprocess.run,
                    [
                        launcher,
                        "--start",
                        str(index),
                        "--count",
                        str(len(range(index, COUNT, len(nodes)))),
                        "--stride",
                        str(len(nodes)),
                        "--output-dir",
                        "/outputs/generated",
                    ],
                    env={**env, "MUXI_RENDER_DEVICE": node},
                    check=True,
                )
                for index, node in enumerate(nodes)
            ]
            for job in jobs:
                job.result()

    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "--cpu",
            "-m",
            "evaluation.arpg_imagenetv2.score",
            "--device",
            "cpu",
        ],
        env={
            **env,
            "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/clean-fid:/opt/tianyi/wam",
            "TIANYI_MUXI_OMP_NUM_THREADS": "16",
        },
        check=True,
    )


if __name__ == "__main__":
    main()
