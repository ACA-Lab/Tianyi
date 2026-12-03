"""Pair Syn-Vis portraits with the fixed 39 Shisei and 11 VITON-HD pose photographs."""

import hashlib
import json
import sys
from pathlib import Path
from urllib.request import urlopen

import requests

from evaluation.matching_pose._benchmark import POSES
from evaluation.matching_pose._benchmark import ROOT as MATCHING_POSE
from evaluation.synvis_faces._portraits import portrait_bytes, portrait_pairs
from evaluation.viton_hd_edit._benchmark import ROOT as VITON
from evaluation.viton_hd_edit._benchmark import URL as VITON_URL
from evaluation.zip_members import download_member

ROOT = Path(__file__).parent


def prepare(count, config_file, output):
    config = json.loads(config_file.read_text())
    inputs = output / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    rubric = {
        "text": config_file.with_name("pose_rubric.txt").read_text(),
        "labels": [
            "Prompt Compliance",
            "Visual Naturalness",
            "Physical & Detail Integrity",
        ],
    }
    (output / "rubrics.json").write_text(json.dumps({"pose_transfer": rubric}))
    poses = json.loads((MATCHING_POSE / "poses.json").read_text())
    substitutions = json.loads((ROOT / "viton_substitutions.json").read_text())
    members = json.loads((VITON / "members.json").read_text())
    with requests.Session() as session, (output / "requests.jsonl").open("w") as out:
        for index, ((name, _), pose) in enumerate(
            zip(portrait_pairs()[:count], poses[:count], strict=True), 1
        ):
            face = inputs / name
            person = portrait_bytes(name)
            face.write_bytes(person)
            member = substitutions.get(str(index))
            if member:
                reference = download_member(
                    session, VITON_URL, member, members[member], inputs
                )
                pose_hash = members[member]["sha256"]
            else:
                reference = inputs / pose
                with urlopen(POSES + pose) as response:
                    picture = response.read()
                reference.write_bytes(picture)
                pose_hash = hashlib.sha256(picture).hexdigest()
            sid = f"{config['fixture_prefix']}{index:03d}"
            req = {
                "sample_id": sid,
                "seed": index + 41,
                "edit_type": "pose_transfer",
                "image": [str(face), str(reference)],
                "prompt": config["instruction"],
                "source_sha256": {
                    "identity_reference": hashlib.sha256(person).hexdigest(),
                    "pose_reference": pose_hash,
                },
                "output": str(output / "images" / f"{sid}.png"),
            }
            out.write(json.dumps(req) + "\n")


if __name__ == "__main__":
    prepare(int(sys.argv[1]), Path(sys.argv[2]), Path("/outputs"))
