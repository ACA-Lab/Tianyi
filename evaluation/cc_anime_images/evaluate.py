"""Score the frozen FBAnimeGAN samples against 99 CC anime illustrations."""

import argparse
import hashlib
import io
import json
import shutil
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from torchmetrics.image import FrechetInceptionDistance, KernelInceptionDistance

DATASET = "alexisVallet/cc-anime-images"
REVISION = "2c0fb017facb338da8dd79372c969fd3f3336738"
INCEPTION = "weights-inception-2015-12-05-6726825d.pth"


def image_tensor(image):
    rgb = image.convert("RGB").resize((299, 299), Image.Resampling.BILINEAR)
    return torch.from_numpy(np.array(rgb)).permute(2, 0, 1)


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
                    yield image_tensor(image)


def cache_inception():
    checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / INCEPTION
    if not checkpoint.exists():
        source = hf_hub_download(
            repo_id="FoundationVision/unitok_external",
            revision="256d2a00d1692acd7d45827a4d32a1607b00eac0",
            filename=INCEPTION,
        )
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, checkpoint)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generated", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    expected = [f"sample_{index:03d}_seed_{42 + index}.png" for index in range(100)]
    paths = sorted(args.generated.glob("*.png"))
    if [path.name for path in paths] != expected:
        raise ValueError("Expected the 100 generated samples for seeds 42–141")

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.set_num_threads(4)
    cache_inception()
    reference = torch.stack(list(reference_images()))
    generated = []
    for path in paths:
        with Image.open(path) as image:
            generated.append(image_tensor(image))
    generated = torch.stack(generated)

    fid = FrechetInceptionDistance(feature=2048, normalize=False).cuda()
    kid = KernelInceptionDistance(
        subsets=100, subset_size=50, feature=2048, normalize=False
    ).cuda()
    for images, real in ((reference, True), (generated, False)):
        for batch in images.split(16):
            batch = batch.cuda()
            fid.update(batch, real=real)
            kid.update(batch, real=real)
    fid_score = fid.compute()
    kid_mean, kid_std = kid.compute()
    result = {
        "dataset_revision": REVISION,
        "generated_count": len(generated),
        "reference_count": len(reference),
        "fid": float(fid_score),
        "kid": float(kid_mean),
        "kid_std": float(kid_std),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
