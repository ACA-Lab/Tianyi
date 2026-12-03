"""Read the frozen VITON-HD inputs from selected ranges in its official ZIP."""

import hashlib
import json
import sys
import zlib
from pathlib import Path

import requests

ROOT = Path(__file__).parent
URL = "https://drive.usercontent.google.com/download?id=1tLx8LRp-sxDp0EcYmYoV_vXdSc-jJ79w&export=download&confirm=t"


def source_image(session, name, members, output):
    spec = members[name]
    start, length = spec["offset"], spec["length"]
    end = start + length - 1
    path = output / name
    if (
        path.exists()
        and hashlib.sha256(path.read_bytes()).hexdigest() == spec["sha256"]
    ):
        return path
    with session.get(
        URL, headers={"Range": f"bytes={start}-{end}"}, stream=True, timeout=90
    ) as response:
        response.raise_for_status()
        if (
            response.status_code != 206
            or response.headers["Content-Range"].split("/")[0] != f"bytes {start}-{end}"
        ):
            raise OSError(
                f"The VITON-HD server did not return the selected bytes for {name}"
            )
        data = zlib.decompress(response.content, -zlib.MAX_WBITS)
    if hashlib.sha256(data).hexdigest() != spec["sha256"]:
        raise ValueError(f"Unexpected VITON-HD image content for {name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def prepare(count, config_file, output):
    settings = json.loads(config_file.read_text())
    rubric = {
        "text": config_file.with_name("viton_rubric.txt").read_text(),
        "labels": settings["labels"],
    }
    (output / "rubrics.json").write_text(json.dumps({settings["edit_type"]: rubric}))
    members = json.loads((ROOT / "members.json").read_text())
    pairs = json.loads((ROOT / "pairs.json").read_text())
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
            }
            names["person"] = names["condition_image"]
            names["garment_reference"] = names["unpaired_garment"]
            sample_id = settings.get("sample_id_template", "{person}").format(
                person=person, position=index + 1
            )
            paths = [
                str(source_image(session, names[role], members, output / "inputs"))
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
            requests_file.write(json.dumps(request) + "\n")


if __name__ == "__main__":
    prepare(int(sys.argv[1]), Path(sys.argv[2]), Path("/outputs"))
