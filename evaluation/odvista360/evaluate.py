"""Generate and score the 20 ODVista360 test panoramas."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
DATA_URL = "https://storage.googleapis.com/odvista/test/HR.zip"
DATA_SHA256 = "0f144f5ad0e22af287d6689347455d79ccd92c8ab5a4f0232bca36041b916277"
SOURCE = "6ab25a8c14919bb2836e58474d2df823895f4a0c"
CAPTIONS_URL = f"https://raw.githubusercontent.com/TencentARC/CubeComposer/{SOURCE}/assets/ODVista360-test-captions.zip"


def video_ids():
    return json.loads(Path(__file__).with_name("fixtures.json").read_text())[
        "video_ids"
    ]


def download_dataset(output, ids):
    split = output / "dataset/test/HR"
    if split.is_dir():
        return
    archive = output / "HR.zip"
    subprocess.run(
        ["curl", "-fL", "--continue-at", "-", "-o", archive, DATA_URL], check=True
    )
    digest = hashlib.sha256()
    with archive.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != DATA_SHA256:
        raise ValueError(f"Unexpected ODVista archive content at {archive}")
    staging = output / "HR-extracted"
    staging.mkdir(exist_ok=True)
    with ZipFile(archive) as dataset:
        for name in dataset.namelist():
            path = Path(name)
            if (
                len(path.parts) >= 2
                and path.suffix == ".png"
                and path.parent.name in ids
            ):
                folder = staging / path.parent.name
                folder.mkdir(exist_ok=True)
                with (
                    dataset.open(name) as source,
                    (folder / path.name).open("wb") as target,
                ):
                    shutil.copyfileobj(source, target)
    with urlopen(CAPTIONS_URL, timeout=60) as source:
        captions = output / "captions.zip"
        captions.write_bytes(source.read())
    caption_dir = staging / "caption"
    caption_dir.mkdir(exist_ok=True)
    with ZipFile(captions) as source:
        for video_id in ids:
            name = f"{video_id}_captions.json"
            (caption_dir / name).write_bytes(source.read(f"caption/{name}"))
            if len(list((staging / video_id).glob("*.png"))) != 100:
                raise ValueError(
                    f"Expected 100 ODVista reference frames for {video_id}"
                )
    split.parent.mkdir(parents=True, exist_ok=True)
    staging.rename(split)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/cubecomposer"))
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    download_dataset(output, video_ids())
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    subprocess.run(
        [
            ROOT / "tianyi/models/cubecomposer/run.sh",
            "--data-root",
            "/outputs/dataset",
            "--output-dir",
            "/outputs/generated",
        ],
        env=env,
        check=True,
    )
    for scorer in ("reference", "vbench"):
        subprocess.run(
            [
                ROOT / "scripts/run_a100.sh",
                "a100-cu117-vbench-custom100",
                "python",
                "-m",
                f"evaluation.odvista360.{scorer}",
            ],
            env=env,
            check=True,
        )


if __name__ == "__main__":
    main()
