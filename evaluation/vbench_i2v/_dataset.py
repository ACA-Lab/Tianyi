"""Prepare the official VBench I2V condition images and their inference requests."""

import argparse
import json
import os
from pathlib import Path
from zipfile import ZipFile

import gdown

HERE = Path(__file__).resolve().parent


def prepare(crop_zip, annotations, fixtures, output, initial_noise_dir=None):
    inputs = output / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    selected = []
    with (
        ZipFile(crop_zip) as archive,
        (output / "requests.jsonl").open("w") as requests,
    ):
        for fixture in fixtures:
            row = annotations[fixture["source_manifest_row"]]
            image = inputs / row["image_name"]
            image.write_bytes(archive.read(fixture["image_archive_member"]))
            request = {
                "image": str(image),
                "prompt": row["prompt_en"],
                "seed": fixture["seed"],
                "output": str(output / "videos" / (fixture["fixture_id"] + ".mp4")),
            }
            if initial_noise_dir is not None:
                request["initial_noise"] = str(
                    initial_noise_dir / f"{fixture['seed']}.pt"
                )
            requests.write(json.dumps(request) + "\n")
            selected.append(row)
    (output / "annotations.json").write_text(json.dumps(selected, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial-noise-dir", type=Path)
    parser.add_argument("--fixtures", type=Path, default=HERE / "fixtures.json")
    args = parser.parse_args()

    spec = json.loads(args.fixtures.read_text())
    cache = Path(os.environ.get("TORCH_HOME", Path.home() / ".cache/torch"))
    cache = cache / "vbench-i2v" / spec["revision"]
    crop_zip = gdown.cached_download(
        spec["crop_zip_url"],
        path=str(cache / "crop.zip"),
        hash="sha256:" + spec["crop_zip_sha256"],
    )
    annotations = gdown.cached_download(
        spec["annotation_url"],
        path=str(cache / "annotations.json"),
        hash="sha256:" + spec["annotation_sha256"],
    )
    prepare(
        crop_zip,
        json.loads(Path(annotations).read_text()),
        spec["fixtures"],
        Path("/outputs"),
        args.initial_noise_dir,
    )


if __name__ == "__main__":
    main()
