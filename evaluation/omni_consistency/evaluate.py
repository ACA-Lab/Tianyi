"""Score 100 fixed OmniConsistency style transfers with DINOv2 ViT-L/14."""

import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from PIL import Image
from torch.nn.functional import cosine_similarity, normalize
from torchvision import transforms

DATASET = "showlab/OmniConsistency"
REVISION = "e94c0159f71b93aa24786b737efb91a44704a4b5"
STYLES = ("Oil_Painting", "Van_Gogh")
PROMPT = (
    "Transfer the style of image2 to image1. Keep the main subjects, object identities, "
    "and scene composition of image1. Apply the illustration style, palette, brushwork, "
    "and texture of image2. Keep background of image1."
)
DINO_SOURCE = "/opt/tianyi/mapanything/dinov2"


def fixtures():
    pairs = []
    for style in STYLES:
        for number in range(1, 51):
            pairs.append(
                {
                    "index": len(pairs),
                    "style": style,
                    "source": f"{style}/src/{number:03d}.png",
                    "target": f"{style}/tar/{number:03d}.png",
                    "reference": f"{style}/tar/{number + 50:03d}.png",
                }
            )
    return pairs


def fetch_dataset(rows):
    files = sorted(
        {row[key] for row in rows for key in ("source", "target", "reference")}
    )
    return Path(
        snapshot_download(
            DATASET, repo_type="dataset", revision=REVISION, allow_patterns=files
        )
    )


def render(rows, dataset, output, *, load=None):
    from tianyi.models.klein_illustration_style_transfer.infer import (
        CONFIG,
        edit,
        load_pipeline,
    )

    config = json.loads(CONFIG.read_text())
    pipe = (load or load_pipeline)(config)
    for row in rows:
        index = row["index"]
        edit(
            pipe,
            {
                "image": [dataset / row["source"], dataset / row["reference"]],
                "prompt": PROMPT,
                "seed": 42 + index,
                "output": output / f"{index:03d}.png",
            },
            config["sampling"],
        )


def summarize(rows, key):
    values = [row[key] for row in rows]
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return {
        "mean": mean,
        "std_population": variance**0.5,
        "min": min(values),
        "max": max(values),
    }


def score(rows, dataset, predictions, *, device="cuda:0"):
    torch.set_num_threads(4)
    model = torch.hub.load(
        DINO_SOURCE, "dinov2_vitl14", source="local", pretrained=True
    )
    model = model.eval().to(device)
    preprocess = transforms.Compose(
        [
            transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ]
    )
    scores = []
    for row in rows:
        index = row["index"]
        images = []
        for path in (
            predictions / f"{index:03d}.png",
            dataset / row["target"],
            dataset / row["source"],
        ):
            with Image.open(path) as image:
                images.append(preprocess(image.convert("RGB")))
        batch = torch.stack(images).to(device)
        with torch.inference_mode():
            embeddings = normalize(
                model.forward_features(batch)["x_norm_clstoken"], dim=-1
            )
            output, target, source = embeddings.split(1)
        scores.append(
            {
                "index": index,
                "style": row["style"],
                "dino_output_target": cosine_similarity(output, target).item(),
                "dino_output_source": cosine_similarity(output, source).item(),
            }
        )
    return {
        "n": len(scores),
        "primary": summarize(scores, "dino_output_target"),
        "secondary": summarize(scores, "dino_output_source"),
        "dataset_revision": REVISION,
        "rows": scores,
    }


def main(render_pairs=render, *, device="cuda:0"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--predictions", type=Path, help="Score existing 000.png–099.png outputs"
    )
    args = parser.parse_args()
    rows = fixtures()
    dataset = fetch_dataset(rows)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    predictions = args.predictions
    if predictions is None:
        predictions = output / "predictions"
        render_pairs(rows, dataset, predictions)
        torch.get_device_module(torch.device(device)).empty_cache()
    result = score(rows, dataset, predictions, device=device)
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "n": result["n"],
                "primary": result["primary"],
                "secondary": result["secondary"],
            }
        )
    )


if __name__ == "__main__":
    main()
