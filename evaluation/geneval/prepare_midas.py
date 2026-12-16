"""Prepare the 100 matched COCO depth maps with DPT Hybrid MiDaS on A100."""

import hashlib
import json
from pathlib import Path

from huggingface_hub.constants import HF_HOME
from PIL import Image

from evaluation.geneval.coco_references import make_reference
from tianyi.models.midas_depth import MidasDepth


def condition_path(image):
    key = hashlib.sha256(image.tobytes()).hexdigest()
    return (
        Path(HF_HOME) / "tianyi/midas-dpt" / f"{image.width}x{image.height}-{key}.png"
    )


def cached_depth(source):
    estimator = None

    def estimate(image):
        nonlocal estimator
        path = condition_path(image)
        if path.is_file():
            with Image.open(path) as depth:
                return depth.convert("RGB")
        if estimator is None:
            estimator = MidasDepth(source, device="mlu:0", attn_implementation="eager")
        return estimator(image)

    return estimate


def main():
    root = Path(__file__).resolve().parents[2]
    config = json.loads(
        (root / "tianyi/models/t2i_adapter_midas_sdxl/config.json").read_text()
    )
    estimate = MidasDepth(config["depth_estimator"], attn_implementation="eager")
    references = Path(__file__).with_name(config["geneval_references"])
    for row in references.read_text().splitlines():
        image = make_reference(json.loads(row)["sources"])
        path = condition_path(image)
        path.parent.mkdir(parents=True, exist_ok=True)
        estimate(image).save(path)


if __name__ == "__main__":
    main()
