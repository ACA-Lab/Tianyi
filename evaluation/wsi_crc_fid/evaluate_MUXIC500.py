"""Generate and score WSI patches on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.wsi_crc_fid.evaluate import COUNT, ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/wsi_crc_fid"))
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    if not args.score_only:
        launcher = ROOT / "tianyi/platforms/MUXI_C500/wsi_generator/run.sh"
        boundaries = (0, 3334, 6667, COUNT)
        for start, end in zip(boundaries[:-1], boundaries[1:], strict=True):
            subprocess.run(
                [
                    launcher,
                    "--start",
                    str(start),
                    "--count",
                    str(end - start),
                    "--output-dir",
                    "/outputs/generated",
                ],
                env=env,
                check=True,
            )
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "--cpu",
            "-m",
            "evaluation.wsi_crc_fid.score",
            "--device",
            "cpu",
        ],
        env={**env, "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/clean-fid"},
        check=True,
    )


if __name__ == "__main__":
    main()
