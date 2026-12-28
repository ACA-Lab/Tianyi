"""Evaluate Asset Harvester on the archived NVIDIA AV example."""

import argparse
import json
import os
import subprocess
from pathlib import Path
from urllib.request import urlretrieve

ROOT = Path(__file__).resolve().parents[2]
REVISION = "fc581868172b284ca50a1fa70825e73769791713"
DATA_URL = f"https://raw.githubusercontent.com/NVIDIA/asset-harvester/{REVISION}/data_samples/rectified_AV_objects"
SAMPLE = "VRU_pedestrians/0d7b602f2da8c364"


def download_views(data_root):
    for role in ("input_views", "reserved_views"):
        directory = data_root / SAMPLE / role
        directory.mkdir(parents=True, exist_ok=True)
        source = f"{DATA_URL}/{SAMPLE}/{role}"
        camera = directory / "camera.json"
        urlretrieve(f"{source}/camera.json", camera)
        metadata = json.loads(camera.read_text())
        for filename in metadata["frame_filenames"] + metadata["mask_filenames"]:
            urlretrieve(f"{source}/{filename}", directory / filename)
    (data_root / "sample_paths.json").write_text(
        json.dumps({"samples": [SAMPLE]}) + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/asset_harvester_av")
    )
    args = parser.parse_args()
    output = args.output_dir.resolve()
    evaluate(
        output,
        ROOT / "tianyi/models/asset_harvester/run.sh",
        [
            ROOT / "scripts/run_a100.sh",
            "a100-cu124-asset-harvester",
            "python",
            "-m",
            "evaluation.asset_harvester_av.score",
        ],
    )


def evaluate(output, launcher, scorer, *, env=None):
    download_views(output / "data")
    env = {**os.environ, **(env or {}), "TIANYI_OUTPUT_DIR": str(output)}
    subprocess.run(
        [
            launcher,
            "--data-root",
            "/outputs/data",
            "--output-dir",
            "/outputs/generated",
            "--num-steps",
            "10",
            "--seed",
            "42",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            *scorer,
            "--ply",
            f"/outputs/generated/{SAMPLE}/gaussians.ply",
            "--reference",
            f"/outputs/data/{SAMPLE}/reserved_views",
            "--output-dir",
            "/outputs",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
