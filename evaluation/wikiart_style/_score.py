"""Score Projected GAN samples against the specified WikiArt validation style."""

import argparse
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

import torch
from PIL import Image

from evaluation.torchmetrics_fid_kid import cache_inception, image_tensor, score


def fetch_references(style):
    manifest = Path(__file__).with_name(f"{style}.json")
    rows = json.loads(manifest.read_text())

    def fetch(row):
        request = Request(row["url"], headers={"User-Agent": "Mozilla/5.0"})
        with urlopen(request, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError(f"WikiArt reference changed: {row['url']}")
        with Image.open(io.BytesIO(data)) as image:
            return image_tensor(image, Image.Resampling.BICUBIC)

    with ThreadPoolExecutor(max_workers=8) as executor:
        return torch.stack(list(executor.map(fetch, rows)))


def main(compute=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    scheme = json.loads(parser.parse_args().config.read_text())["evaluation"]
    output = Path("/outputs")
    paths = sorted((output / "generated").glob("*.png"))
    if len(paths) != 100:
        raise ValueError(f"Expected 100 generated artworks, found {len(paths)}")

    torch.manual_seed(42)
    torch.set_num_threads(8)
    torch.set_num_interop_threads(2)
    cache_inception()
    reference = fetch_references(scheme["style"])
    generated = []
    for path in paths:
        with Image.open(path) as image:
            generated.append(image_tensor(image, Image.Resampling.BICUBIC))

    result = {
        "style": scheme["style"],
        "generated_count": len(generated),
        "reference_count": len(reference),
        **(
            compute(reference, torch.stack(generated))
            if compute
            else score(reference, torch.stack(generated), device=scheme["device"])
        ),
    }
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
