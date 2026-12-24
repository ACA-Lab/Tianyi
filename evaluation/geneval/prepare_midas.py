"""Prepare matched COCO depth maps with DPT Hybrid MiDaS on A100."""

import argparse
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=(
            "t2i_adapter_midas_sdxl",
            "shakker_flux_controlnet_depth",
            "jasper_flux_controlnet_depth",
            "control_lora_depth_128_sdxl",
        ),
        default="t2i_adapter_midas_sdxl",
    )
    parser.add_argument(
        "--full", action="store_true", help="Use all 553 GenEval prompts."
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    config = json.loads(
        (root / "tianyi/models" / args.model / "config.json").read_text()
    )
    options = {}
    if args.model in ("t2i_adapter_midas_sdxl", "shakker_flux_controlnet_depth"):
        options["attn_implementation"] = "eager"
    estimate = MidasDepth(config["depth_estimator"], **options)
    references = Path(__file__).with_name("coco_val2014_553.jsonl")
    rows = references.read_text().splitlines()
    if not args.full:
        rows = rows[:100]
    for row in rows:
        image = make_reference(json.loads(row)["sources"])
        path = condition_path(image)
        path.parent.mkdir(parents=True, exist_ok=True)
        estimate(image).save(path)


if __name__ == "__main__":
    main()
