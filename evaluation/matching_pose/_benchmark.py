"""Prepare paired Syn-Vis portraits and Shisei mannequin poses for ImgEdit Judge."""

import hashlib
import json
import sys
from pathlib import Path
from urllib.request import urlopen

from evaluation.synvis_faces._portraits import portrait_bytes, portrait_pairs

ROOT = Path(__file__).parent
POSES = "https://raw.githubusercontent.com/wquguru/shisei/26522a708c77088eda4631327b15d8d05f6281c0/images/clay/w900/"
INSTRUCTION = "matchingpose9b, make the person in the first reference match the mannequin pose in the second reference, studio lighting"


def prepare(count, model_id, output):
    inputs = output / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    rubric = {
        "text": (ROOT / "rubric.txt").read_text().format(model_id=model_id),
        "labels": [
            "Prompt Compliance",
            "Visual Naturalness",
            "Physical & Detail Integrity",
        ],
    }
    (output / "rubrics.json").write_text(json.dumps({"pose_transfer": rubric}))
    poses = json.loads((ROOT / "poses.json").read_text())
    pairs = zip(portrait_pairs()[:count], poses[:count], strict=True)
    with (output / "requests.jsonl").open("w") as requests:
        for index, ((face, _), pose) in enumerate(pairs, 1):
            sample_id = f"m1337-pose-{index:03d}"
            portrait = portrait_bytes(face)
            with urlopen(POSES + pose) as response:
                mannequin = response.read()
            (inputs / face).write_bytes(portrait)
            (inputs / pose).write_bytes(mannequin)
            req = {
                "sample_id": sample_id,
                "edit_type": "pose_transfer",
                "prompt": INSTRUCTION,
                "image": [str(inputs / face), str(inputs / pose)],
                "source_sha256": {
                    "face_reference": hashlib.sha256(portrait).hexdigest(),
                    "mannequin_pose": hashlib.sha256(mannequin).hexdigest(),
                },
                "seed": 41 + index,
                "output": str(output / "images" / f"{sample_id}.png"),
            }
            requests.write(json.dumps(req) + "\n")


if __name__ == "__main__":
    config = json.loads(Path(sys.argv[2]).read_text())
    prepare(int(sys.argv[1]), config["model_id"], Path("/outputs"))
