"""Build IDR0160 reference crops and measure their Clean-FID distribution."""

import hashlib
import json
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import torch
from cleanfid.fid import fid_from_feats, get_files_features
from cleanfid.inception_torchscript import InceptionV3W
from PIL import Image

from evaluation.clean_fid.metrics import prepare_inception


def reference_crops(fixtures, folder):
    folder.mkdir(exist_ok=True)
    paths = []
    for row in fixtures["samples"]:
        output = folder / row["output"]
        paths.append(str(output))
        if (
            output.is_file()
            and hashlib.sha256(output.read_bytes()).hexdigest() == row["sha256"]
        ):
            continue
        x, y = row["crop_xy"]
        channels = []
        for plane, (low, high) in zip(row["planes"], fixtures["stretch"]):
            url = fixtures["source"] + plane["filename"]
            with urlopen(url, timeout=60) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != plane["sha256"]:
                raise ValueError(f"Source TIFF changed: {url}")
            with Image.open(BytesIO(data)) as source:
                crop = np.asarray(source)[y : y + 256, x : x + 256].astype(np.float32)
            stretched = np.clip((crop - low) / (high - low) * 255, 0, 255)
            channels.append(np.rint(stretched).astype(np.uint8))
        Image.fromarray(np.stack(channels, axis=-1)).save(output)
        if hashlib.sha256(output.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Unexpected projection bytes: {output.name}")
    return paths


def kid_values(reference, generated):
    rng = np.random.RandomState(20261109)
    size = 50
    dim = reference.shape[1]
    scores = []
    for _ in range(100):
        x = reference[rng.choice(len(reference), size, replace=False)]
        y = generated[rng.choice(len(generated), size, replace=False)]
        within = (x @ x.T / dim + 1) ** 3 + (y @ y.T / dim + 1) ** 3
        cross = (x @ y.T / dim + 1) ** 3
        scores.append(
            ((within.sum() - np.trace(within)) / (size - 1) - 2 * cross.sum() / size)
            / size
        )
    return np.asarray(scores, dtype=np.float64)


def main():
    output = Path("/outputs")
    fixtures = json.loads(Path(__file__).with_name("fixtures.json").read_text())
    refs = reference_crops(fixtures, output / "reference")
    generated = [str(output / "generated" / f"{i:04d}.png") for i in range(len(refs))]
    prepare_inception()
    torch.set_num_threads(8)
    torch.set_num_interop_threads(4)
    device = torch.device("cpu")
    model = InceptionV3W("/tmp", download=False, resize_inside=False).eval()
    ref, gen = (
        get_files_features(
            files, model, num_workers=4, batch_size=8, device=device, mode="clean"
        )
        for files in (refs, generated)
    )
    kid = kid_values(ref, gen)
    result = {
        "cleanfid_kid_poly3_subset50_mean": float(kid.mean()),
        "kid_subset_std": float(kid.std(ddof=1)),
        "cleanfid_fid": float(fid_from_feats(gen, ref)),
        "reference_count": len(ref),
        "generated_count": len(gen),
    }
    np.savez_compressed(output / "inception_features.npz", reference=ref, generated=gen)
    np.save(output / "kid_subset_values.npy", kid)
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
