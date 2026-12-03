"""Build the paired material-transfer requests from the official AnyEdit-Test ZIP."""

import hashlib
import json
import sys
import tarfile
from pathlib import Path
from zipfile import ZipFile

import torch
from huggingface_hub import hf_hub_download

from evaluation.imgedit._benchmark import DATASET, MEMBERS, ROOT, judge_prompt

URL = "https://drive.usercontent.google.com/download?id=1V-Z4agWoTMzAYkRJQ1BNz0-i79eAVWt4&export=download&confirm=t"
SHA256 = "a8b4d04258c624319ed0e63155f7320acdca831b5547c154a344a5bb75a78c27"
ANNOTATIONS = "anybench/visual_material_transfer/edit_result.json"
ROLES = {
    "source": "original subject/scene before material editing; preserve object shape and unrequested regions",
    "material_reference": "the target material appearance exemplar; do not replace source identity/composition with its pictured object",
}


def material_rubric(original, schema):
    rubric = judge_prompt(original, schema)
    role_order = "; ".join(
        f"{i}. {name}: {description}"
        for i, (name, description) in enumerate(ROLES.items(), 1)
    )
    rubric["text"] = rubric["text"].replace(
        "two images (before and after editing) and the corresponding editing instructions.",
        f"named reference inputs in this order: {role_order}. The final image is the generated edited result. "
        "Evaluate the source image against the generated result using the material reference for the instructed attribute change.",
    )
    return rubric


def prepare(archive, count, output):
    (output / "inputs").mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as data, (output / "requests.jsonl").open("w") as requests:
        records = json.loads(data.read(ANNOTATIONS))
        for index, row in enumerate(records[:count], 1):
            sample_id = f"anyedit-material-{index:03d}"
            images = []
            hashes = {}
            for role, key in (
                ("source", "image_file"),
                ("material_reference", "visual_input"),
            ):
                image = data.read(row[key])
                path = output / "inputs" / f"{sample_id}-{role}.jpg"
                path.write_bytes(image)
                images.append(str(path))
                hashes[role] = hashlib.sha256(image).hexdigest()
            instruction = row["edit"].replace(
                "[V*]", "the material reference in image2"
            )
            request = {
                "sample_id": sample_id,
                "edit_type": "adjust",
                "prompt": "change materials of image1 to match the reference in image2. "
                + instruction,
                "image": images,
                "source_sha256": hashes,
                "seed": 41 + index,
                "output": str(output / "images" / f"{sample_id}.png"),
            }
            requests.write(json.dumps(request) + "\n")


def main():
    cache = Path(torch.hub.get_dir())
    cache.mkdir(parents=True, exist_ok=True)
    archive = cache / f"AnyEdit-Test-{SHA256[:8]}.zip"
    if not archive.is_file():
        torch.hub.download_url_to_file(URL, str(archive), hash_prefix=SHA256)
    output = Path("/outputs")
    prepare(archive, int(sys.argv[1]), output)
    benchmark = hf_hub_download(**DATASET, filename="Benchmark.tar")
    with tarfile.open(benchmark) as data:
        original = json.load(data.extractfile(f"{MEMBERS}/judge_prompt.json"))["adjust"]
    schema = json.loads((ROOT / "response_schema.json").read_text())
    (output / "rubrics.json").write_text(
        json.dumps({"adjust": material_rubric(original, schema)})
    )


if __name__ == "__main__":
    main()
