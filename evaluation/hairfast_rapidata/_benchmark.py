"""Prepare the aligned photo triples and frozen HairFastGAN Judge rubric."""

import hashlib
import json
import shutil
import sys
from pathlib import Path

import dlib
from huggingface_hub import hf_hub_download
from PIL import Image
from utils.shape_predictor import align_face

from evaluation.rapidata_swap._benchmark import fetch_photo_assets
from tianyi.models.hairfastgan.infer import LANDMARKS, REPO, REVISION

ROOT = Path(__file__).resolve().parent
PROMPT = "Keep the face identity from image 1, transfer hairstyle shape from image 2 and hair color from image 3."
ROLES = ("face_image", "shape_image", "color_image")


def prepare(count, output):
    inputs = output / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    photos = json.loads((ROOT / "photos.json").read_text())
    files, credits = fetch_photo_assets(
        ((photo, "reference_face") for photo in photos), inputs
    )
    (output / "attribution.json").write_text(
        json.dumps(credits, ensure_ascii=False, indent=2) + "\n"
    )
    predictor = dlib.shape_predictor(
        hf_hub_download(REPO, LANDMARKS, revision=REVISION)
    )
    aligned = []
    for photo in photos:
        name = photo["photo_id"]
        with Image.open(files[name]) as source:
            [image] = align_face(
                [source.convert("RGB")], predictor=predictor, return_tensors=False
            )
        path = inputs / f"{name}-aligned.png"
        image.save(path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != photo["aligned_sha256"]:
            raise ValueError(f"Aligned reference differs for {name}")
        aligned.append((str(path), digest))

    with (output / "requests.jsonl").open("w") as file:
        for index in range(count):
            face = index % 10
            group = index // 10
            shape = (face + 1 + group) % 10
            color = (face + 6 + group % 4) % 10
            references = [aligned[i] for i in (face, shape, color)]
            sample = f"m56-hair-{index + 1:03d}"
            request = {
                "sample_id": sample,
                "edit_type": "replace",
                "prompt": PROMPT,
                "image": [path for path, _ in references],
                "source_sha256": {
                    role: sha for role, (_, sha) in zip(ROLES, references, strict=True)
                },
                "aligned": True,
                "seed": 42 + index,
                "output": str(output / "images" / f"{sample}.png"),
            }
            file.write(json.dumps(request) + "\n")
    shutil.copyfile(ROOT / "rubric.json", output / "rubrics.json")


if __name__ == "__main__":
    prepare(int(sys.argv[1]), Path("/outputs"))
