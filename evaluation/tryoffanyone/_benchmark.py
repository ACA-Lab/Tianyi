"""Fetch the person images, author masks, and paired garments for the Judge."""

import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import requests
from huggingface_hub import hf_hub_download

from evaluation.viton_hd_edit._benchmark import ROOT as VITON_ROOT
from evaluation.viton_hd_edit._benchmark import URL
from evaluation.zip_members import download_member

ROOT = Path(__file__).parent
MASKS_REPO = "ixarchakos/tryOffAnyone"
MASKS_REVISION = "141ca652718a1414908b68cee1f0fc55d72d8cec"


def fetch_image(session, member, spec, directory):
    start = spec["offset"]
    end = start + spec["length"] - 1
    return download_member(
        session, f"{URL}&tianyi_range={start}-{end}", member, spec, directory
    )


def prepare(count, output):
    fixture = json.loads((ROOT / "fixture.json").read_text())
    people = json.loads((VITON_ROOT / "members.json").read_text())
    garments = json.loads((ROOT / "garments.json").read_text())
    rubric = {
        "text": (ROOT / "rubric.txt").read_text(),
        "labels": [
            "Prompt Compliance",
            "Visual Naturalness",
            "Physical & Detail Integrity",
        ],
    }
    (output / "rubrics.json").write_text(json.dumps({"extract": rubric}))
    directory = output / "inputs"
    masks_dir = directory / "masks"
    masks_dir.mkdir(parents=True, exist_ok=True)
    masks_zip = hf_hub_download(MASKS_REPO, "masks.zip", revision=MASKS_REVISION)
    with (
        ZipFile(masks_zip) as masks,
        requests.Session() as session,
        (output / "requests.jsonl").open("w") as stream,
    ):
        for index, sample in enumerate(fixture["samples"][:count]):
            sample_id = sample["id"]
            filename = f"{sample_id}.jpg"
            mask_bytes = masks.read(f"masks/{filename}")
            if hashlib.sha256(mask_bytes).hexdigest() != sample["mask_sha256"]:
                raise ValueError(f"Unexpected author mask for {sample_id}")
            mask = masks_dir / filename
            mask.write_bytes(mask_bytes)
            person_member = f"test/image/{filename}"
            garment_member = f"test/cloth/{filename}"
            person = fetch_image(
                session, person_member, people[person_member], directory
            )
            garment = fetch_image(
                session, garment_member, garments[garment_member], directory
            )
            request = {
                "sample_id": sample_id,
                "edit_type": "extract",
                "prompt": fixture["instruction"],
                "image": [str(person), str(mask)],
                "judge_references": [str(garment)],
                "seed": 42 + index,
                "output": str(output / "images" / f"{sample_id}.png"),
            }
            stream.write(json.dumps(request) + "\n")


if __name__ == "__main__":
    prepare(int(sys.argv[1]), Path("/outputs"))
