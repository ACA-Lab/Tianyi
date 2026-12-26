"""Prepare the COCO validation requests and score their generated images."""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from evaluation.coco_images import coco_sources

from . import canny, shuffle
from .learned_lines import load_cropped_lineart, load_method

HERE = Path(__file__).resolve().parent
OUTPUT = Path("/outputs")
PROTOCOLS = {"canny": canny, "shuffle": shuffle}


class ConditionImage:
    def __init__(self, method):
        self.method = method

    def prepare(self, image, seed, target):
        self.method.make_condition(image, seed).save(target)

    def score(self, path, generated):
        with Image.open(path) as raw:
            condition = raw.convert("RGB").resize((512, 512), Image.Resampling.NEAREST)
        return self.method.score(condition, generated)


def load_protocol(name):
    if name == "lineart_384":
        return ConditionImage(load_cropped_lineart())
    if name == "dexined":
        from .dexined import DexiNedEdges

        return ConditionImage(DexiNedEdges())
    if name == "depth":
        from .depth import RelativeDepth

        return RelativeDepth()
    if name == "segmentation":
        from .segmentation import SemanticSegmentation

        return SemanticSegmentation()
    if name == "dpt_normals":
        from .dpt_normals import DptNormals

        return ConditionImage(DptNormals())
    if name == "normalbae":
        from .normalbae import NormalBae

        return ConditionImage(NormalBae())
    return ConditionImage(PROTOCOLS[name] if name in PROTOCOLS else load_method(name))


def write_requests(output, protocol, sources):
    conditions = output / "conditions"
    conditions.mkdir(parents=True, exist_ok=True)
    with (output / "requests.jsonl").open("w") as requests:
        for item, source in sources:
            position = item["sample_index"]
            condition = conditions / f"{position:03d}.png"
            with Image.open(source) as image:
                protocol.prepare(image.convert("RGB"), 42 + position, condition)
            request = {
                "sample_index": position,
                "image_id": item["image_id"],
                "prompt": item["caption"],
                "seed": 42 + position,
                "image": str(condition),
                "output": str(output / "images" / f"{position:03d}.png"),
            }
            requests.write(json.dumps(request) + "\n")


def score(output, protocol, *, numpy_mean=False, min_output_std=None):
    results = []
    for line in (output / "requests.jsonl").read_text().splitlines():
        request = json.loads(line)
        with Image.open(request["output"]) as generated:
            image = generated.convert("RGB")
            if min_output_std is not None and np.asarray(image).std() < min_output_std:
                raise ValueError(
                    f"Near-constant generated image at {request['output']}"
                )
            values = protocol.score(Path(request["image"]), image)
        results.append(
            {"image_id": request["image_id"], "seed": request["seed"], **values}
        )
    scores = [row["score"] for row in results]
    result = {
        "sample_count": len(results),
        "mean": float(np.mean(scores)) if numpy_mean else sum(scores) / len(scores),
        "samples": results,
    }
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["mean"])


def run(mode, model, *, protocol_loader=load_protocol, min_output_std=None):
    config = json.loads(
        (HERE.parents[1] / "tianyi/models" / model / "config.json").read_text()
    )
    protocol = protocol_loader(config["coco_condition"])
    if mode == "prepare":
        fixtures = json.loads(
            (HERE / config.get("condition_fixtures", "samples.json")).read_text()
        )
        if "condition_indices" in config:
            by_index = {row["sample_index"]: row for row in fixtures}
            fixtures = [by_index[index] for index in config["condition_indices"]]
        write_requests(OUTPUT, protocol, coco_sources(OUTPUT, fixtures))
    else:
        score(
            OUTPUT,
            protocol,
            numpy_mean=config.get("numpy_mean", False),
            min_output_std=min_output_std,
        )


if __name__ == "__main__":
    run(*sys.argv[1:])
