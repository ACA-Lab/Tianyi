"""Prepare SDXL Control-LoRA depth maps on A100 for paired C500 evaluation."""

import hashlib
import json
from pathlib import Path

from huggingface_hub.constants import HF_HOME

from evaluation.geneval.coco_references import make_reference
from tianyi.models.control_lora_depth_128_sdxl import infer


def condition_path(image):
    key = hashlib.sha256(image.tobytes()).hexdigest()
    return (
        Path(HF_HOME) / "tianyi/midas-dpt" / f"{image.width}x{image.height}-{key}.png"
    )


def main():
    config = json.loads(Path(infer.__file__).with_name("config.json").read_text())
    estimate = infer.MidasDepth(config["depth_estimator"])
    references = Path(__file__).with_name("coco_val2014_553.jsonl")
    for row in references.read_text().splitlines()[:100]:
        image = make_reference(json.loads(row)["sources"])
        path = condition_path(image)
        path.parent.mkdir(parents=True, exist_ok=True)
        estimate(image).save(path)


if __name__ == "__main__":
    main()
