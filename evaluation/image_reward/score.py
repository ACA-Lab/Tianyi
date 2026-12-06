"""Evaluate ImageReward on the 466 human-ranked prompt groups."""

import argparse
import json
from importlib import import_module
from io import BytesIO
from itertools import combinations
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from transformers import set_seed

TEST_SET = "https://raw.githubusercontent.com/zai-org/ImageReward/78f8051059b34fef8e0032ccb40561c23a2ddbbb/data/test.json"


def compare_pairs(ranks, rewards):
    correct = comparable = 0
    for i, j in combinations(range(len(ranks)), 2):
        if ranks[i] != ranks[j]:
            comparable += 1
            correct += (ranks[i] - ranks[j]) * (rewards[i] - rewards[j]) < 0
    return correct, comparable


def main(*, model_package="tianyi.models", device="cuda:0"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    infer = import_module(f"{model_package}.{args.model}.infer")
    source = infer.model_source()
    with urlopen(TEST_SET) as response:
        groups = json.load(response)
    archive = hf_hub_download(**source, filename="test_images.zip")
    set_seed(42)
    if device == "cuda:0":
        torch.backends.cudnn.benchmark = False
    model = infer.load(source, device=device)
    correct = comparable = 0
    with (
        ZipFile(archive) as photos,
        (args.output_dir / "groups.jsonl").open("w") as stream,
        torch.inference_mode(),
    ):
        for group in groups:
            images = []
            for name in group["generations"]:
                with Image.open(BytesIO(photos.read(f"test_images/{name}"))) as image:
                    images.append(image.convert("RGB"))
            ranking, rewards = model.inference_rank(group["prompt"], images)
            hits, pairs = compare_pairs(group["ranking"], rewards)
            correct += hits
            comparable += pairs
            stream.write(
                json.dumps(
                    {
                        **group,
                        "model_ranking": ranking,
                        "rewards": rewards,
                        "correct": hits,
                        "pairs": pairs,
                    }
                )
                + "\n"
            )
    metrics = {
        "accuracy": correct / comparable,
        "correct_pairs": correct,
        "comparable_pairs": comparable,
        "groups": len(groups),
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
