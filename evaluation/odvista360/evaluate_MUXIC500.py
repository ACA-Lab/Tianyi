"""Generate and score the 20 ODVista360 test panoramas on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.odvista360.evaluate import ROOT, download_dataset, video_ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/cubecomposer_c500")
    )
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    download_dataset(output, video_ids())
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MUXI_C500/cubecomposer/run.sh",
            "--data-root",
            "/outputs/dataset",
            "--output-dir",
            "/outputs/generated",
        ],
        env=env,
        check=True,
    )
    env["TIANYI_MUXI_OMP_NUM_THREADS"] = "8"
    env["TIANYI_MUXI_PYTHONPATH"] = (
        "/opt/tianyi/cubecomposer/score:/opt/tianyi/vbench-runtime/lib/python3.10/site-packages"
    )
    for scorer in ("reference", "vbench"):
        subprocess.run(
            [ROOT / "scripts/run_muxic500.sh", "-m", f"evaluation.odvista360.{scorer}"],
            env=env,
            check=True,
        )


if __name__ == "__main__":
    main()
