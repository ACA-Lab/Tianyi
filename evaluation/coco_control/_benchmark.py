"""Prepare the COCO validation requests and score their generated images."""

import hashlib
import json
import sys
from pathlib import Path
from urllib.request import urlopen

from PIL import Image

from . import canny, shuffle
from .learned_lines import load_method

HERE = Path(__file__).resolve().parent
OUTPUT = Path("/outputs")
PROTOCOLS = {"canny": canny, "shuffle": shuffle}


def prepare(output, protocol, fixtures):
    sources, conditions = output / "sources", output / "conditions"
    sources.mkdir(parents=True, exist_ok=True)
    conditions.mkdir(parents=True, exist_ok=True)
    with (output / "requests.jsonl").open("w") as requests:
        for item in fixtures:
            name = f"COCO_val2014_{item['image_id']:012d}.jpg"
            source = sources / name
            if not source.exists():
                url = f"https://s3.amazonaws.com/images.cocodataset.org/val2014/{name}"
                with urlopen(url) as response:
                    data = response.read()
                if hashlib.sha256(data).hexdigest() != item["source_sha256"]:
                    raise ValueError(f"COCO source digest differs for {name}")
                source.write_bytes(data)
            position = item["sample_index"]
            condition = conditions / f"{position:03d}.png"
            with Image.open(source) as image:
                protocol.make_condition(image.convert("RGB"), 42 + position).save(
                    condition
                )
            request = {
                "sample_index": position,
                "image_id": item["image_id"],
                "prompt": item["caption"],
                "seed": 42 + position,
                "image": str(condition),
                "output": str(output / "images" / f"{position:03d}.png"),
            }
            requests.write(json.dumps(request) + "\n")


def score(output, protocol):
    results = []
    for line in (output / "requests.jsonl").read_text().splitlines():
        request = json.loads(line)
        with (
            Image.open(request["image"]) as raw,
            Image.open(request["output"]) as generated,
        ):
            condition = raw.convert("RGB").resize((512, 512), Image.Resampling.NEAREST)
            values = protocol.score(condition, generated.convert("RGB"))
        results.append(
            {"image_id": request["image_id"], "seed": request["seed"], **values}
        )
    result = {
        "sample_count": len(results),
        "mean": sum(row["score"] for row in results) / len(results),
        "samples": results,
    }
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["mean"])


if __name__ == "__main__":
    mode, model = sys.argv[1:]
    config = json.loads(
        (HERE.parents[1] / "tianyi/models" / model / "config.json").read_text()
    )
    name = config["coco_condition"]
    protocol = PROTOCOLS[name] if name in PROTOCOLS else load_method(name)
    if mode == "prepare":
        prepare(OUTPUT, protocol, json.loads((HERE / "samples.json").read_text()))
    else:
        score(OUTPUT, protocol)
