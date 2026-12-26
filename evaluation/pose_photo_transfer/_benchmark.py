"""Pair Syn-Vis portraits with the fixed 39 Shisei and 11 VITON-HD pose photographs."""

import hashlib
import json
import sys
import tarfile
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


def download_poses(names, inputs):
    revision = POSES.split("/images/")[0].rsplit("/", 1)[1]
    url = f"https://codeload.github.com/wquguru/shisei/tar.gz/{revision}"
    paths = {
        f"shisei-{revision}/images/clay/w900/{name}": inputs / name for name in names
    }
    with (
        urlopen(url) as response,
        tarfile.open(fileobj=response, mode="r|gz") as archive,
    ):
        for member in archive:
            if member.name in paths:
                with archive.extractfile(member) as source:
                    paths.pop(member.name).write_bytes(source.read())
                if not paths:
                    return
    raise FileNotFoundError(f"Missing Shisei poses {list(paths)}")


def pairs(count, inputs):
    inputs.mkdir(parents=True, exist_ok=True)
    poses = json.loads((MATCHING_POSE / "poses.json").read_text())
    substitutions = json.loads((ROOT / "viton_substitutions.json").read_text())
    members = json.loads((VITON / "members.json").read_text())
    download_poses(
        [
            pose
            for i, pose in enumerate(poses[:count], 1)
            if str(i) not in substitutions
        ],
        inputs,
    )
    with requests.Session() as session:
        for index, ((name, _), pose) in enumerate(
            zip(portrait_pairs()[:count], poses[:count], strict=True), 1
        ):
            face = inputs / name
            face.write_bytes(portrait_bytes(name))
            member = substitutions.get(str(index))
            if member:
                reference = download_member(
                    session, VITON_URL, member, members[member], inputs
                )
            else:
                reference = inputs / pose
            yield index, face, reference


def prepare(count, config_file, output):
    config = json.loads(config_file.read_text())
    output.mkdir(parents=True, exist_ok=True)
    rubric = {
        "text": config_file.with_name("pose_rubric.txt").read_text(),
        "labels": [
            "Prompt Compliance",
            "Visual Naturalness",
            "Physical & Detail Integrity",
        ],
    }
    (output / "rubrics.json").write_text(json.dumps({"pose_transfer": rubric}))
    with (output / "requests.jsonl").open("w") as out:
        for index, face, reference in pairs(count, output / "inputs"):
            sid = f"{config['fixture_prefix']}{index:03d}"
            req = {
                "sample_id": sid,
                "seed": index + 41,
                "edit_type": "pose_transfer",
                "image": [str(face), str(reference)],
                "prompt": config["instruction"],
                "source_sha256": {
                    "identity_reference": hashlib.sha256(face.read_bytes()).hexdigest(),
                    "pose_reference": hashlib.sha256(
                        reference.read_bytes()
                    ).hexdigest(),
                },
                "output": str(output / "images" / f"{sid}.png"),
            }
            out.write(json.dumps(req) + "\n")


if __name__ == "__main__":
    prepare(int(sys.argv[1]), Path(sys.argv[2]), Path("/outputs"))
