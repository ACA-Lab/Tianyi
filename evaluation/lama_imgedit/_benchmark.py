"""Prepare the original Judge requests and LaMa's separate masked crops."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download
from PIL import Image

from evaluation.imgedit._benchmark import DATASET, ROOT, prepare


def prepare_masks(output):
    with Path(__file__).with_name("fixtures.jsonl").open() as file:
        fixtures = {row["sample_id"]: row for row in map(json.loads, file)}
    request_path = output / "requests.jsonl"
    requests = list(map(json.loads, request_path.read_text().splitlines()))
    inputs = output / "lama_inputs"
    inputs.mkdir(exist_ok=True)
    for row in requests:
        sample_id = row["sample_id"]
        fixture = fixtures[sample_id]
        if row["source_sha256"] != fixture["source_sha256"]:
            raise ValueError(f"ImgEdit source differs for sample {sample_id}")
        image_file = f"{sample_id}.png"
        mask_file = f"{sample_id}_mask.png"
        with Image.open(output / "inputs" / f"{sample_id}.jpg") as original:
            crop = (
                original.convert("RGB")
                .resize(tuple(fixture["resize"]), Image.Resampling.BICUBIC)
                .crop(tuple(fixture["crop"]))
            )
        if hashlib.sha256(crop.tobytes()).hexdigest() != fixture["crop_rgb_sha256"]:
            raise ValueError(f"LaMa crop differs for sample {sample_id}")
        crop.save(inputs / image_file)
        mask = np.zeros(512 * 512, dtype=np.uint8)
        rle = fixture["mask_rle"]
        for start, length in zip(rle[::2], rle[1::2], strict=True):
            mask[start : start + length] = 255
        Image.fromarray(mask.reshape(512, 512)).save(inputs / mask_file)
        row["model_image"] = f"/outputs/lama_inputs/{image_file}"
        row["mask"] = f"/outputs/lama_inputs/{mask_file}"
    request_path.write_text("".join(json.dumps(row) + "\n" for row in requests))


if __name__ == "__main__":
    archive = hf_hub_download(**DATASET, filename="Benchmark.tar")
    ids = json.loads((ROOT / "samples.json").read_text())
    output = Path("/outputs")
    prepare(archive, output, ids[: int(sys.argv[1])])
    prepare_masks(output)
