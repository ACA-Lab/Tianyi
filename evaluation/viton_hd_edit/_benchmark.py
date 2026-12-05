"""Read the frozen VITON-HD inputs from selected ranges in its official ZIP."""

import json
import sys
from pathlib import Path

import requests

from evaluation.zip_members import download_member

ROOT = Path(__file__).parent
URL = "https://drive.usercontent.google.com/download?id=1tLx8LRp-sxDp0EcYmYoV_vXdSc-jJ79w&export=download&confirm=t"


def prepare(count, config_file, output):
    settings = json.loads(config_file.read_text())
    rubric = {
        "text": config_file.with_name("viton_rubric.txt").read_text(),
        "labels": settings["labels"],
    }
    (output / "rubrics.json").write_text(json.dumps({settings["edit_type"]: rubric}))
    members = json.loads((ROOT / "members.json").read_text())
    pairs = json.loads((ROOT / "pairs.json").read_text())
    descriptions = settings.get("garment_descriptions")
    appearance_offset = settings.get("appearance_offset", 0)
    with (
        requests.Session() as session,
        (output / "requests.jsonl").open("w") as requests_file,
    ):
        for index, pair in enumerate(pairs[:count]):
            person = pair["person"]
            names = {
                "condition_image": f"test/image/{person}.jpg",
                "agnostic_mask": f"test/agnostic-mask/{person}_mask.png",
                "unpaired_garment": f"test/cloth/{pair['garment']}.jpg",
                "densepose": f"test/image-densepose/{person}.jpg",
            }
            names["person"] = names["condition_image"]
            appearance_index = (index + appearance_offset) % len(pairs)
            names["appearance_person"] = (
                f"test/image/{pairs[appearance_index]['person']}.jpg"
            )
            names["garment_reference"] = names["unpaired_garment"]
            sample_id = settings.get("sample_id_template", "{person}").format(
                person=person, position=index + settings.get("position_offset", 1)
            )
            paths = [
                str(
                    download_member(
                        session,
                        URL,
                        names[role],
                        members[names[role]],
                        output / "inputs",
                    )
                )
                for role in settings["roles"]
            ]
            request = {
                "sample_id": sample_id,
                "edit_type": settings["edit_type"],
                "prompt": settings["instruction"],
                "image": paths,
                "source_sha256": {
                    role: members[names[role]]["sha256"] for role in settings["roles"]
                },
                "seed": 42 + index,
                "output": str(output / "images" / f"{sample_id}.png"),
            }
            if descriptions is not None:
                request["garment_description"] = descriptions[index]
            requests_file.write(json.dumps(request) + "\n")


if __name__ == "__main__":
    prepare(int(sys.argv[1]), Path(sys.argv[2]), Path("/outputs"))
