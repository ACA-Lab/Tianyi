"""Place an RGBA product reference inside an XYXY box in a scene."""

import argparse
import gc
import json
from pathlib import Path

import torch
from finegrain_toolbox.flux import Model, TextEncoder
from finegrain_toolbox.processors import product_placement
from huggingface_hub import hf_hub_download
from PIL import Image

from tianyi.models.modelscope_files import download_files

BASE = Path(__file__).parents[1] / "kontext_dev" / "base.json"


def read_requests():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--scene", type=Path)
    source.add_argument("--requests", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--bbox", nargs=4, type=int, metavar=("X0", "Y0", "X1", "Y1"))
    parser.add_argument("--prompt", default="Add this in the box")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.requests:
        return [json.loads(line) for line in args.requests.read_text().splitlines()]
    if args.reference is None or args.bbox is None or args.output is None:
        parser.error("--scene requires --reference, --bbox and --output")
    return [
        {**vars(args), "image": [args.scene, args.reference], "bbox_xyxy": args.bbox}
    ]


def load(config, prompts, device="cuda:0"):
    base = download_files(**json.loads(BASE.read_text()))
    checkpoint = hf_hub_download(**config["lora"])
    device = torch.device(device)
    dtype = torch.bfloat16
    encoder = TextEncoder.from_pretrained(base, device=device, dtype=dtype)
    embeddings = {text: encoder.encode(text).to(device="cpu") for text in prompts}
    del encoder
    gc.collect()
    torch.get_device_module(device).empty_cache()
    model = Model.from_pretrained(base, device=device, dtype=dtype)
    path = Path(checkpoint)
    model.transformer.load_lora_adapter(
        str(path.parent), weight_name=path.name, adapter_name="inserter"
    )
    return model, embeddings


def generate(model, embeddings, request, steps):
    scene_path, reference_path = request["image"]
    with Image.open(scene_path) as source, Image.open(reference_path) as cutout:
        scene, reference = source.copy(), cutout.copy()
    if reference.mode != "RGBA":
        raise ValueError("The reference must be an RGBA product cutout")
    result = product_placement.process(
        model=model,
        scene=scene,
        reference=reference,
        bbox=tuple(request["bbox_xyxy"]),
        prompt=embeddings[request["prompt"]].to(device=model.device, dtype=model.dtype),
        seed=request["seed"],
        num_steps=steps,
    )
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    result.output.save(output)


def main(device="cuda:0"):
    requests = read_requests()
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    prompts = dict.fromkeys(row["prompt"] for row in requests)
    model, embeddings = load(config, prompts, device)
    for request in requests:
        generate(model, embeddings, request, config["num_steps"])


if __name__ == "__main__":
    main()
