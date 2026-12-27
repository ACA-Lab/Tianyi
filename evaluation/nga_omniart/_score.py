"""Score OmniArt with ImageNet Inception features on 100 NGA paintings."""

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


def reference_images():
    rows = json.loads(Path(__file__).with_name("references.json").read_text())

    def fetch(row):
        with urlopen(row["url"], timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError(f"NGA source image changed: {row['url']}")
        with Image.open(io.BytesIO(data)) as source:
            image = source.convert("RGB")
        image.thumbnail((256, 256), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (256, 256), "white")
        canvas.paste(image, ((256 - image.width) // 2, (256 - image.height) // 2))
        return canvas

    with ThreadPoolExecutor(max_workers=8) as executor:
        return list(executor.map(fetch, rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", nargs="?")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(4)
    output = Path("/outputs")
    paths = sorted((output / "generated").glob("*.png"))
    if len(paths) != 100:
        raise ValueError(f"Expected 100 OmniArt samples, found {len(paths)}")
    weights = Inception_V3_Weights.IMAGENET1K_V1
    model = inception_v3(weights=weights)
    model.aux_logits = False
    model.AuxLogits = None
    model.fc = torch.nn.Identity()
    model.eval().to(args.device)

    real = features(reference_images(), model, weights.transforms(), device=args.device)
    generated = []
    for path in paths:
        with Image.open(path) as image:
            generated.append(image.convert("RGB"))
    fake = features(generated, model, weights.transforms(), device=args.device)
    result = {
        "reference_count": len(real),
        "generated_count": len(fake),
        **distribution_scores(real, fake),
    }
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
