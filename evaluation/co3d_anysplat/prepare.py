"""Prepare four views from each of the first ten frozen CO3D scenes."""

import json
from pathlib import Path

from evaluation.co3d_pose.data import scenes

VIEW_SLOTS = (0, 2, 4, 6)


def main():
    output = Path("/outputs")
    with (output / "requests.jsonl").open("w") as file:
        for position, (name, images, annotations) in enumerate(
            scenes(output, limit=10)
        ):
            selection = [annotations[slot] for slot in VIEW_SLOTS]
            (images[0].parent / "cameras.json").write_text(json.dumps(selection) + "\n")
            request = {
                "images": [str(images[slot]) for slot in VIEW_SLOTS],
                "seed": 42 + position,
                "output": str(output / "predictions" / f"{name}.npz"),
            }
            file.write(json.dumps(request) + "\n")


if __name__ == "__main__":
    main()
