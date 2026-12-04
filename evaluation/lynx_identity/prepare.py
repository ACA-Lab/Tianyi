"""Fetch the official VBench-I2V files and restore the 15 selected conditions."""

import json
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import gdown

OUTPUT = Path("/outputs")
HERE = Path(__file__).resolve().parent


def prepare():
    spec = json.loads((HERE.parent / "vbench_i2v/fixtures.json").read_text())
    cache = Path.home() / ".cache/torch/vbench-i2v" / spec["revision"]
    crop = gdown.cached_download(
        spec["crop_zip_url"],
        path=str(cache / "crop.zip"),
        hash="sha256:" + spec["crop_zip_sha256"],
    )
    info = gdown.cached_download(
        spec["annotation_url"],
        path=str(cache / "annotations.json"),
        hash="sha256:" + spec["annotation_sha256"],
    )
    rows = json.loads(Path(info).read_text())
    manifest = json.loads((HERE / "fixtures.json").read_text())
    condition = OUTPUT / "conditions"
    condition.mkdir(exist_ok=True)
    requests = []
    with ZipFile(crop) as archive:
        for index, sample in enumerate(manifest):
            row = rows[sample["source_index"]]
            data = archive.read(f"crop/1-1/{row['image_name']}")
            if sha256(data).hexdigest() != sample["sha256"]:
                raise ValueError(
                    f"Unexpected condition image for VBench row {sample['source_index']}"
                )
            image = condition / f"{index:03}.jpg"
            image.write_bytes(data)
            requests.append(
                json.dumps(
                    {
                        "image": str(image),
                        "prompt": row["prompt_en"],
                        "seed": 42 + index,
                        "output": str(OUTPUT / "videos" / f"{index:03}.mp4"),
                    }
                )
            )
    for label, values in (("single", requests[:2]), ("dual", requests[2:])):
        (OUTPUT / f"{label}.jsonl").write_text("\n".join(values) + "\n")


if __name__ == "__main__":
    prepare()
