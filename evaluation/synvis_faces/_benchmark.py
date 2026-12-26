"""Bind original Syn-Vis face and subject pairs to the archived model-specific Judge rubric."""

import hashlib
import json
import sys
from pathlib import Path

from ._portraits import portrait_bytes, portrait_pairs


def prepare(count, config_file, output):
    config = json.loads(config_file.read_text())
    rubric = {
        "text": config.get("rubric")
        or config_file.with_name("synvis_rubric.txt").read_text().removesuffix("\n"),
        "labels": config["labels"],
    }
    inputs = output / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    (output / "rubrics.json").write_text(json.dumps({config["edit_type"]: rubric}))
    order = config.get("image_order", [0, 1])
    with (output / "requests.jsonl").open("w") as requests:
        for index, pair in enumerate(portrait_pairs()[:count], 1):
            sample_id = f"{config['fixture_prefix']}{index:03d}"
            images = []
            hashes = {}
            for role, filename in zip(
                config["roles"], (pair[i] for i in order), strict=True
            ):
                content = portrait_bytes(filename)
                image = inputs / filename
                image.write_bytes(content)
                images.append(str(image))
                hashes[role] = hashlib.sha256(content).hexdigest()
            request = {
                "sample_id": sample_id,
                "edit_type": config["edit_type"],
                "prompt": config["instruction"],
                "image": images,
                "source_sha256": hashes,
                "seed": 41 + index,
                "output": str(output / "images" / f"{sample_id}.png"),
            }
            requests.write(json.dumps(request) + "\n")


if __name__ == "__main__":
    prepare(int(sys.argv[1]), Path(sys.argv[2]), Path("/outputs"))
