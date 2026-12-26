"""Score the Mineskin outputs against the frozen RGBA reference textures."""

import argparse
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import torch
from PIL import Image

from evaluation.torchmetrics_fid_kid import cache_inception, image_tensor, score

DATASET = "honvert/minecraft-skins"
REVISION = "9567ea70ef7a7c60fe4fcb12892665b599d99985"


def composite(image):
    rgba = image.convert("RGBA")
    background = Image.new("RGBA", rgba.size, (127, 127, 127, 255))
    return image_tensor(
        Image.alpha_composite(background, rgba), Image.Resampling.NEAREST
    )


def reference_images():
    manifest = json.loads(Path(__file__).with_name("references.json").read_text())
    query = urlencode(
        dict(dataset=DATASET, revision=REVISION, config="default", split="train")
    )
    with urlopen(
        f"https://datasets-server.huggingface.co/first-rows?{query}", timeout=60
    ) as response:
        rows = {row["row_idx"]: row["row"] for row in json.load(response)["rows"]}

    def fetch(row):
        with urlopen(rows[row["row_idx"]]["image"]["src"], timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError(f"Reference skin changed at dataset row {row['row_idx']}")
        with Image.open(io.BytesIO(data)) as image:
            return composite(image)

    with ThreadPoolExecutor(max_workers=8) as pool:
        return torch.stack(list(pool.map(fetch, manifest)))


def main(compute=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, nargs="?")
    parser.add_argument("--device", choices=("cuda", "cpu"))
    args = parser.parse_args()
    device = args.device
    if device is None:
        device = (
            json.loads(args.config.read_text())["evaluation"]["device"]
            if args.config
            else "cuda"
        )
    output = Path("/outputs")
    paths = sorted((output / "generated").glob("*.png"))
    if len(paths) != 100:
        raise ValueError(f"Expected 100 generated skins, found {len(paths)}")
    torch.manual_seed(42)
    torch.set_num_threads(8)
    torch.set_num_interop_threads(2)
    cache_inception()
    reference = reference_images()
    generated = []
    for path in paths:
        with Image.open(path) as image:
            generated.append(composite(image))
    result = {
        "dataset_revision": REVISION,
        "reference_count": len(reference),
        "generated_count": len(generated),
        **(
            compute(reference, torch.stack(generated))
            if compute
            else score(reference, torch.stack(generated), device=device)
        ),
    }
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
