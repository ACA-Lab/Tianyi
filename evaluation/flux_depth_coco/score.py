"""Score source and generated depth-map agreement on the frozen COCO subset."""

import argparse
import json
from importlib import import_module
from pathlib import Path
from statistics import mean

import numpy as np
from huggingface_hub import snapshot_download
from image_gen_aux import DepthPreprocessor
from PIL import Image

from evaluation.coco_control.depth import spearman
from evaluation.flux_depth_coco.data import prepare
from tianyi.models.flux_control import generate

MODEL = "LiheYoung/depth-anything-large-hf"
REVISION = "27ccb0920352c0c37b3a96441873c8d37bd52fb6"


def load_depth(device="cuda"):
    checkpoint = snapshot_download(
        MODEL, revision=REVISION, allow_patterns=["config.json", "model.safetensors"]
    )
    processor = DepthPreprocessor.from_pretrained(checkpoint, local_files_only=True)
    processor.model.to(device)
    return processor


def depth_array(depth):
    return np.asarray(depth.convert("L"), dtype=np.float32) / 255


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["flux_1_depth_dev"])
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--model-package",
        choices=("tianyi.models", "tianyi.platforms.MLU_590"),
        default="tianyi.models",
    )
    args = parser.parse_args()
    output = args.output_dir
    config_path = (
        Path(__file__).resolve().parents[2]
        / "tianyi/models/flux_1_depth_dev/config.json"
    )
    config = json.loads(config_path.read_text())
    infer = import_module(f"{args.model_package}.{args.model}.infer")
    pipeline = infer.load_pipeline(config)
    processor = load_depth(device=pipeline._execution_device)
    rows = []
    for fixture, source in prepare(output):
        stem = f"coco_val_{fixture['image_id']:012d}"
        control = output / f"{stem}_depth_condition.png"
        generated = output / f"{stem}_generated.png"
        condition = processor(source)[0]
        condition.convert("RGB").save(control)
        generate(
            pipeline,
            {
                "image": control,
                "prompt": fixture["caption"],
                "seed": 42,
                "output": generated,
            },
            config["sampling"],
        )
        with Image.open(generated) as image:
            depth = processor(image.convert("RGB"))[0]
        rows.append(
            {
                "image_id": fixture["image_id"],
                "caption_id": fixture["caption_id"],
                "depth_spearman": spearman(depth_array(condition), depth_array(depth)),
            }
        )
    metrics = {"value": mean(row["depth_spearman"] for row in rows), "samples": rows}
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(metrics["value"])


if __name__ == "__main__":
    main()
