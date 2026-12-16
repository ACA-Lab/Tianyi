"""Measure cubic KID and FID against the frozen public portrait crops."""

import hashlib
import json
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import torch
from cleanfid.fid import fid_from_feats, get_folder_features
from cleanfid.inception_torchscript import InceptionV3W
from PIL import Image

from evaluation.clean_fid.metrics import prepare_inception


def reference_crops(rows, folder):
    folder.mkdir(exist_ok=True)
    for row in rows:
        output = folder / row["crop_file"]
        if (
            output.is_file()
            and hashlib.sha256(output.read_bytes()).hexdigest() == row["crop_sha256"]
        ):
            continue
        with urlopen(row["original_url"], timeout=30) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != row["original_sha256"]:
            raise ValueError(f"Source image changed: {row['original_url']}")
        with Image.open(BytesIO(data)) as image:
            crop = image.convert("RGB").crop(tuple(row["crop_box_xyxy"]))
            crop.resize((256, 256), Image.Resampling.LANCZOS).save(output)
        if hashlib.sha256(output.read_bytes()).hexdigest() != row["crop_sha256"]:
            raise ValueError(f"Unexpected crop bytes: {output.name}")


def kid_values(reference, generated):
    rng = np.random.RandomState(20261109)
    size = 30
    dim = reference.shape[1]
    values = []
    for _ in range(100):
        a = reference[rng.choice(len(reference), size, replace=False)]
        b = generated[rng.choice(len(generated), size, replace=False)]
        aa = (a @ a.T / dim + 1) ** 3
        bb = (b @ b.T / dim + 1) ** 3
        ab = (a @ b.T / dim + 1) ** 3
        within = (aa.sum() - np.trace(aa)) / (size * (size - 1)) + (
            bb.sum() - np.trace(bb)
        ) / (size * (size - 1))
        values.append(within - 2 * ab.sum() / (size * size))
    return np.asarray(values)


def main(device="cuda:0"):
    output = Path("/outputs")
    rows = json.loads(Path(__file__).with_name("references.json").read_text())
    reference = output / "references"
    reference_crops(rows, reference)
    prepare_inception()
    device = torch.device(device)
    inception = (
        InceptionV3W("/tmp", download=False, resize_inside=False).to(device).eval()
    )
    features = []
    for name in ("references", "generated"):
        values = get_folder_features(
            str(output / name),
            model=inception,
            num_workers=2,
            batch_size=16,
            device=device,
            mode="clean",
        )
        if values.shape != (len(rows), 2048):
            raise ValueError(
                f"Unexpected Inception feature shape for {name}: {values.shape}"
            )
        np.save(output / f"{name}_features.npy", values)
        features.append(values)
    ref, generated = features
    kid = kid_values(ref, generated)
    np.save(output / "kid_subset_values.npy", kid)
    result = {
        "cleanfid_kid_poly3_subset30_mean": float(kid.mean()),
        "kid_subset_std": float(kid.std(ddof=1)),
        "cleanfid_fid": float(fid_from_feats(ref, generated)),
        "reference_count": len(ref),
        "generated_count": len(generated),
    }
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
