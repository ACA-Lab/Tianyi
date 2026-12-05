"""Score the generated patches against the public CRC-VAL-HE-7K validation set."""

import hashlib
import json
from itertools import islice
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor

from evaluation.pytorch_fid_features import (
    frechet_distance,
    load_inception,
    polynomial_kid,
)
from evaluation.wsi_crc_fid.evaluate import COUNT

DATASET = "CRC-VAL-HE-7K.zip"
DATASET_URL = f"https://zenodo.org/records/1214456/files/{DATASET}?download=1"
DATASET_MD5 = "2fd1651b4f94ebd818ebf90ad2b6ce06"
REFERENCE_COUNT = 7180
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def dataset_archive(root):
    archive = root / DATASET
    if not archive.exists():
        torch.hub.download_url_to_file(DATASET_URL, str(archive))
    digest = hashlib.md5()
    with archive.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != DATASET_MD5:
        raise ValueError(f"CRC validation archive checksum mismatch: {archive}")
    return archive


def generated_patches(paths):
    for path in paths:
        with Image.open(path) as image:
            if image.size != (256, 256):
                raise ValueError(f"Expected a 256x256 patch: {path}")
            yield image.convert("RGB")


def reference_patches(archive):
    with ZipFile(archive) as source:
        members = [
            member
            for member in source.infolist()
            if not member.is_dir()
            and Path(member.filename).suffix.lower() in IMAGE_SUFFIXES
        ]
        if len(members) != REFERENCE_COUNT:
            raise ValueError(
                f"Expected {REFERENCE_COUNT} reference patches, got {len(members)}"
            )
        for member in members:
            with source.open(member) as stream, Image.open(stream) as image:
                yield image.convert("RGB").resize((256, 256), Image.Resampling.BICUBIC)


@torch.inference_mode()
def features(model, patches):
    chunks = []
    tensors = map(to_tensor, patches)
    while batch := list(islice(tensors, 64)):
        chunks.append(model(torch.stack(batch).cuda())[0].flatten(1).cpu().numpy())
    return np.concatenate(chunks)


def main():
    root = Path("/outputs")
    generated = sorted((root / "generated").glob("*.png"))
    if [path.name for path in generated] != [f"{i:06d}.png" for i in range(COUNT)]:
        raise ValueError(f"Expected {COUNT} numbered WSI patches")
    archive = dataset_archive(root)

    model = load_inception("cuda")
    gen = features(model, generated_patches(generated))
    ref = features(model, reference_patches(archive))
    kid, kid_std = polynomial_kid(gen, ref)
    result = {
        "fid": frechet_distance(gen, ref),
        "kid_mean": kid,
        "kid_std": kid_std,
        "generated_count": len(gen),
        "reference_count": len(ref),
    }
    (root / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
