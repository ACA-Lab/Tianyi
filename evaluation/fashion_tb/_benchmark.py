"""Download original Fashion-TB JPEGs and prepare the frozen try-on requests."""

import json
import sys
from pathlib import Path

import requests

from evaluation.zip_members import download_member

ROOT = Path(__file__).parent
URL = "https://drive.usercontent.google.com/download?id=1UmvESilaZ0l_XAI9zrF3wtPdXB0T53OA&export=download&confirm=t"
ROLES = ["condition_image", "garment_top", "garment_bottom"]


def prepare(count, settings_file, output):
    settings = json.loads(settings_file.read_text())
    pairs = json.loads((ROOT / "pairs.json").read_text())
    members = json.loads((ROOT / "members.json").read_text())
    rubric = {
        "text": settings_file.with_name("rubric.txt").read_text(),
        "labels": [
            "Prompt Compliance",
            "Visual Naturalness",
            "Physical & Detail Integrity",
        ],
    }
    (output / "rubrics.json").write_text(json.dumps({"replace": rubric}))
    with requests.Session() as session, (output / "requests.jsonl").open("w") as stream:
        for i, pair in enumerate(pairs[:count]):
            paths = [
                str(
                    download_member(
                        session, URL, name, members[name], output / "inputs"
                    )
                )
                for name in pair
            ]
            sid = f"{settings['fixture_prefix']}{i + 1:03d}"
            request = {
                "sample_id": sid,
                "seed": 42 + i,
                "edit_type": "replace",
                "image": paths,
                "prompt": settings["prompts"][i],
                "source_sha256": dict(
                    zip(ROLES, (members[name]["sha256"] for name in pair), strict=True)
                ),
                "output": str(output / "images" / f"{sid}.png"),
            }
            stream.write(json.dumps(request) + "\n")


if __name__ == "__main__":
    prepare(int(sys.argv[1]), Path(sys.argv[2]), Path("/outputs"))
