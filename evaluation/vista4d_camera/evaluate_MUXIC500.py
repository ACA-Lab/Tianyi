"""Evaluate Vista4D on the same 15 camera paths as A100."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.vista4d_camera.evaluate import (
    DATASET,
    REVISION,
    ROOT,
    download_inputs,
    select_metadata,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/vista4d/camera_muxic500")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    output = args.output_dir.resolve()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    if not args.score_only:
        data = output / "dataset"
        data.mkdir(parents=True, exist_ok=True)
        hub = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
        source = f"{hub}/datasets/{DATASET}/resolve/{REVISION}"
        videos = select_metadata(source, data)
        download_inputs(source, data, videos)
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500/vista4d/run.sh",
                "--metadata",
                "/outputs/dataset/metadata.csv",
                "--reconstruction-dir",
                "/outputs/dataset/recon_and_seg",
                "--camera-dir",
                "/outputs/dataset/cameras",
                "--output-dir",
                "/outputs",
            ],
            env=env,
            check=True,
        )

    env["TIANYI_MUXI_PYTHONPATH"] = "/opt/tianyi/transformers-4.57"
    subprocess.run(
        [ROOT / "scripts/run_muxic500.sh", "-m", "evaluation.vista4d_camera.score"],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
