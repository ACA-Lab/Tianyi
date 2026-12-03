"""Read frozen person-replacement examples and the paired targets used by the Judge."""

import hashlib
import json
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).parent
DATASETS = {
    "stablellama": (
        "stablellama/change_eye_face_head_person",
        "953f6eabae78fcfad7e1e1fb002c3a0ff7aff527",
        ("train/source", "train/reference", "train/target"),
    ),
    "h3_validation": (
        "NTdote/H3-Character-Swap-v1",
        "9adf340caa0d74157cc28ec356e3b03255aea9c5",
        (
            "data/edits/validation/source_images",
            "data/edits/validation/character_references",
            "data/edits/validation/targets",
        ),
    ),
}
ROLES = ("source_image", "reference_image", "ground_truth_target")


def prepare(count, output):
    fixtures = json.loads((ROOT / "fixtures.json").read_text())[:count]
    rubric = {
        "text": (ROOT / "rubric.txt").read_text(),
        "labels": [
            "Prompt Compliance",
            "Visual Naturalness",
            "Physical & Detail Integrity",
        ],
    }
    (output / "rubrics.json").write_text(json.dumps({"person_replacement": rubric}))
    with (output / "requests.jsonl").open("w") as requests:
        for position, row in enumerate(fixtures, 1):
            group, image_id = row["sample_id"].split(":", 1)
            repo, revision, directories = DATASETS[group]
            paths = []
            for folder, sha in zip(directories, row["sha256"], strict=True):
                path = hf_hub_download(
                    repo_id=repo,
                    repo_type="dataset",
                    revision=revision,
                    filename=f"{folder}/{image_id}.png",
                )
                if hashlib.sha256(Path(path).read_bytes()).hexdigest() != sha:
                    raise ValueError(
                        f"Unexpected dataset image for {row['sample_id']} in {folder}"
                    )
                paths.append(path)
            source, reference, target = paths
            request = {
                "sample_id": row["sample_id"],
                "edit_type": "person_replacement",
                "prompt": row["prompt"],
                "image": [source, reference],
                "judge_references": [target],
                "source_sha256": dict(zip(ROLES, row["sha256"], strict=True)),
                "seed": position + 41,
                "output": str(
                    output / "images" / f"imgedit-m1319-character-{position:03d}.png"
                ),
            }
            requests.write(json.dumps(request) + "\n")


if __name__ == "__main__":
    prepare(int(sys.argv[1]), Path("/outputs"))
