"""Run the 15-camera Vista4D CLIP evaluation on MLU590."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation.vista4d_camera.evaluate import (  # noqa: E402
    DATASET,
    REVISION,
    ROOT,
    download_inputs,
    select_metadata,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["vista4d"], default="vista4d")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/vista4d/camera-mlu590")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    output = args.output_dir.resolve()
    data = output / "dataset"
    data.mkdir(parents=True, exist_ok=True)
    hub = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    source = f"{hub}/datasets/{DATASET}/resolve/{REVISION}"
    videos = select_metadata(source, data)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    if not args.score_only:
        download_inputs(source, data, videos)
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MLU_590/vista4d/run.sh",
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
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--vista4d",
            "-m",
            "evaluation.vista4d_camera._score_MLU590",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
