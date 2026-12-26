"""Score generated butterflies against 100 pinned iNaturalist observations."""

import argparse
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

import torch
from PIL import Image
from torchvision.models import Inception_V3_Weights, inception_v3

from evaluation.inception_distribution import distribution_scores, features
from evaluation.lanczos import thumbnail


def prepare_photo(data):
    with Image.open(io.BytesIO(data)) as source:
        image = thumbnail(source.convert("RGB"), 64)
    canvas = Image.new("RGB", (64, 64), "white")
    canvas.paste(image, ((64 - image.width) // 2, (64 - image.height) // 2))
    return canvas


def fetch_reference(row):
    with urlopen(row["photo_url"], timeout=60) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != row["source_sha256"]:
        raise ValueError(f"Source photo changed: {row['observation_id']}")
    return prepare_photo(data)


def main(device="cuda:0"):
    output = Path("/outputs")
    image_paths = sorted((output / "generated").glob("*.png"))
    rows = json.loads(Path(__file__).with_name("references.json").read_text())
    if [path.name for path in image_paths] != [
        f"{index:04d}.png" for index in range(len(rows))
    ]:
        raise ValueError("Expected one numbered sample per iNaturalist reference")
    with ThreadPoolExecutor(max_workers=8) as pool:
        references = list(pool.map(fetch_reference, rows))
    generated = []
    for path in image_paths:
        with Image.open(path) as image:
            generated.append(image.convert("RGB"))

    weights = Inception_V3_Weights.IMAGENET1K_V1
    model = inception_v3(weights=weights)
    model.aux_logits = False
    model.AuxLogits = None
    model.fc = torch.nn.Identity()
    model.eval().to(device)
    transform = weights.transforms()
    real = features(references, model, transform, device)
    fake = features(generated, model, transform, device)
    result = {
        "reference_count": len(real),
        "generated_count": len(fake),
        **distribution_scores(real, fake),
    }
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, nargs="?")
    args = parser.parse_args()
    device = (
        json.loads(args.config.read_text())["evaluation"]["device"]
        if args.config
        else "cuda"
    )
    main(device)
