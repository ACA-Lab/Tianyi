"""Score the frozen FBAnimeGAN samples against 99 CC anime illustrations."""

import argparse
import hashlib
import io
import json
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve

import torch
from PIL import Image

from evaluation.torchmetrics_fid_kid import cache_inception, image_tensor, score

DATASET = "alexisVallet/cc-anime-images"
REVISION = "2c0fb017facb338da8dd79372c969fd3f3336738"


def reference_images():
    references = json.loads(Path(__file__).with_name("references.json").read_text())
    url = f"https://codeload.github.com/{DATASET}/tar.gz/{REVISION}"
    with TemporaryDirectory() as temporary:
        archive_path = Path(temporary) / "reference.tar.gz"
        urlretrieve(url, archive_path)
        with tarfile.open(archive_path) as archive:
            prefix = f"cc-anime-images-{REVISION}/images/"
            for name, expected_hash in references.items():
                with archive.extractfile(prefix + name) as member:
                    raw = member.read()
                if hashlib.sha256(raw).hexdigest() != expected_hash:
                    raise ValueError(f"Archived reference hash changed for {name}")
                with Image.open(io.BytesIO(raw)) as image:
                    yield image_tensor(image, Image.Resampling.BILINEAR)


def inputs(generated):
    expected = [f"sample_{index:03d}_seed_{42 + index}.png" for index in range(100)]
    paths = sorted(generated.glob("*.png"))
    if [path.name for path in paths] != expected:
        raise ValueError("Expected the 100 generated samples for seeds 42–141")

    reference = torch.stack(list(reference_images()))
    samples = []
    for path in paths:
        with Image.open(path) as image:
            samples.append(image_tensor(image, Image.Resampling.BILINEAR))
    return reference, torch.stack(samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generated", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    torch.manual_seed(42)
    if args.device == "cuda":
        torch.cuda.manual_seed_all(42)
    torch.set_num_threads(4)
    cache_inception()
    reference, generated = inputs(args.generated)
    result = {
        "dataset_revision": REVISION,
        "generated_count": len(generated),
        "reference_count": len(reference),
        **score(reference, generated, device=args.device),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
