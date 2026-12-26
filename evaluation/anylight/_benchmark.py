"""Prepare the published HY3D-Bench character pairs for the relighting Judge."""

import argparse
import json
import shutil
import subprocess
import tarfile
from pathlib import Path

from huggingface_hub import hf_hub_download
from PIL import Image

from evaluation.zip_members import file_hash
from tianyi.models.anylight.infer import load_pipeline
from tianyi.models.diffusers_img2img import sample_image

ROOT = Path(__file__).parent
DATASET = "tencent/HY3D-Bench"
REVISION = "61bf79ec51ea70a98a2ce1bba49240781ca6f4d0"
SHARD = "618a310b3d654d6894c221cdda0cccc3"
LABELS = [
    "Lighting Transfer Fidelity",
    "Subject and Pose Preservation",
    "Visual Quality",
]


def extract_members(pairs, kind, extension, field, directory):
    archive = hf_hub_download(
        DATASET,
        f"synthetic/{kind}/{SHARD}.tar.gz",
        revision=REVISION,
        repo_type="dataset",
    )
    members = {
        f"{SHARD}/{index}_image.{extension}": (
            directory / f"{index:02d}.{extension}",
            pair[field],
        )
        for index, pair in enumerate(pairs, 1)
    }
    with tarfile.open(archive, "r|gz") as stream:
        for member in stream:
            if member.name not in members:
                continue
            destination, expected = members.pop(member.name)
            with stream.extractfile(member) as source, destination.open("wb") as output:
                shutil.copyfileobj(source, output)
            if file_hash(destination) != expected:
                raise ValueError(f"Unexpected HY3D-Bench shard member {member.name}")
            if not members:
                return
    raise FileNotFoundError(f"Missing shard members: {', '.join(members)}")


def regenerate(pairs, directory, blender, preview_loader):
    directory.mkdir(parents=True, exist_ok=True)
    extract_members(pairs, "img", "png", "source", directory)
    extract_members(pairs, "glb", "glb", "mesh", directory)
    subprocess.run(
        [
            blender,
            "--background",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python",
            ROOT / "_render.py",
            "--",
            directory,
            str(len(pairs)),
        ],
        check=True,
    )
    preview = preview_loader(json.loads((ROOT / "preview.json").read_text()))
    for index in range(1, len(pairs) + 1):
        with Image.open(directory / f"{index:02d}.png") as source:
            image = source.convert("RGB")
        request = {
            "prompt": "Turn the image into a preview render.",
            "seed": 41 + index,
            "output": directory / f"{index:02d}_image1_material_preview.png",
        }
        sample_image(
            preview, request, {"num_inference_steps": 8}, image, generator_device="cpu"
        )


def prepare(count, output, *, blender="blender", preview_loader=load_pipeline):
    pairs = json.loads((ROOT / "pairs.json").read_text())[:count]
    directory = output / "frozen_inputs"
    frozen = directory.is_dir()
    if not frozen:
        directory = output / "regenerated_inputs"
        regenerate(pairs, directory, blender, preview_loader)
    rubric = {"text": (ROOT / "rubric.txt").read_text(), "labels": LABELS}
    (output / "rubrics.json").write_text(json.dumps({"relighting": rubric}))
    with (output / "requests.jsonl").open("w") as requests:
        for index, pair in enumerate(pairs, 1):
            preview = directory / f"{index:02d}_image1_material_preview.png"
            render = directory / f"{index:02d}_image2_blender_cycles.png"
            input_hashes = [file_hash(preview), file_hash(render)]
            if frozen and input_hashes != [pair["preview"], pair["render"]]:
                raise ValueError(f"Frozen input hashes differ for {pair['id']}")
            request = {
                "sample_id": pair["id"],
                "edit_type": "relighting",
                "image": [str(preview), str(render)],
                "source_sha256": input_hashes,
                "input_origin": "frozen" if frozen else "regenerated",
                "output": str(output / "images" / f"{pair['id']}.png"),
                "prompt": "Apply the lighting from image 2 to image 1.",
                "seed": 41 + index,
            }
            requests.write(json.dumps(request) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("count", type=int)
    parser.add_argument("--blender", default="blender")
    args = parser.parse_args()
    prepare(args.count, Path("/outputs"), blender=args.blender)
