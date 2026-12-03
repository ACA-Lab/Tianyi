"""Prepare the 50 published TIMIR input images and their Judge requests."""

import hashlib
import json
import sys
import tarfile
import zipfile
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download

from evaluation.imgedit._benchmark import DATASET, MEMBERS, ROOT, judge_prompt

URL = "https://data.mendeley.com/public-files/datasets/3jhhtc57t5/files/d83c39d5-f542-4726-be00-b8698a2a1664/file_downloaded"
ZIP_SHA256 = "296dd75ddb7b1a2c34d6a07b536c560bc3ff9e2ccf27a39d1c4ca8319bdd248f"
INSTRUCTION = "Enhance this low-light photograph to improve visibility while preserving the depicted content and natural colors."


def prepare(archive, output, samples, prefix):
    input_dir = output / "inputs"
    input_dir.mkdir(parents=True, exist_ok=True)
    with (
        zipfile.ZipFile(archive) as data,
        (output / "requests.jsonl").open("w") as requests,
    ):
        for index, row in enumerate(samples):
            source = data.read(row["member"])
            if hashlib.sha256(source).hexdigest() != row["sha256"]:
                raise ValueError(f"Image digest differs for {row['member']}")
            sample_id = f"{prefix}{index:03d}"
            image = input_dir / f"{sample_id}.jpg"
            image.write_bytes(source)
            request = {
                "sample_id": sample_id,
                "edit_type": "adjust",
                "prompt": INSTRUCTION,
                "image": str(image),
                "seed": 42 + index,
                "source_sha256": row["sha256"],
                "output": str(output / "images" / f"{sample_id}.png"),
            }
            requests.write(json.dumps(request) + "\n")


def main():
    size = int(sys.argv[1])
    config = json.loads(Path(sys.argv[2]).read_text())
    samples = json.loads(Path(__file__).with_name("samples.json").read_text())
    cache = Path(torch.hub.get_dir())
    cache.mkdir(parents=True, exist_ok=True)
    archive = cache / "timir-v1-296dd75d.zip"
    if not archive.is_file():
        torch.hub.download_url_to_file(URL, str(archive), hash_prefix=ZIP_SHA256)
    output = Path("/outputs")
    prepare(archive, output, samples[:size], config["fixture_prefix"])
    benchmark = hf_hub_download(**DATASET, filename="Benchmark.tar")
    with tarfile.open(benchmark) as data:
        original = json.load(data.extractfile(f"{MEMBERS}/judge_prompt.json"))["adjust"]
    schema = json.loads((ROOT / "response_schema.json").read_text())
    (output / "rubrics.json").write_text(
        json.dumps({"adjust": judge_prompt(original, schema)})
    )


if __name__ == "__main__":
    main()
