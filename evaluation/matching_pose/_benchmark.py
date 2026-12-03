"""Prepare paired Syn-Vis portraits and Shisei mannequin poses for ImgEdit Judge."""

import hashlib
import json
import sys
from pathlib import Path
from urllib.request import urlopen

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).parent
PORTRAITS = {
    "repo_id": "retowyss/Syn-Vis-v0",
    "repo_type": "dataset",
    "revision": "100262732989e77f38cd831d70a376a93735006a",
}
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
    pairs = json.loads((ROOT / "pairs.json").read_text())
    with (output / "requests.jsonl").open("w") as requests:
        for index, (face, pose) in enumerate(pairs[:count], 1):
            sample_id = f"m1337-pose-{index:03d}"
            portrait = Path(
                hf_hub_download(**PORTRAITS, filename=f"images/headshot/{face}")
            ).read_bytes()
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
