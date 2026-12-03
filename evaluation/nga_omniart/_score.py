"""Score OmniArt with ImageNet Inception features on 100 NGA paintings."""

import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import torch
from PIL import Image
from torchvision.models import Inception_V3_Weights, inception_v3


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


@torch.inference_mode()
def features(images, model, transform):
    vectors = []
    for start in range(0, len(images), 16):
        batch = torch.stack([transform(image) for image in images[start : start + 16]])
        vectors.append(model(batch.cuda()).float().cpu().numpy())
    return np.concatenate(vectors)


def distribution_scores(real, fake):
    real_mean, fake_mean = real.mean(axis=0), fake.mean(axis=0)
    centered_real = (real - real_mean) / np.sqrt(len(real) - 1)
    centered_fake = (fake - fake_mean) / np.sqrt(len(fake) - 1)
    # At this sample count, the low-rank factors avoid a 2048-square matrix square root.
    singular_values = np.linalg.svd(centered_real @ centered_fake.T, compute_uv=False)
    fid = (
        np.square(real_mean - fake_mean).sum()
        + np.square(centered_real).sum()
        + np.square(centered_fake).sum()
        - 2 * singular_values.sum()
    )
    rng = np.random.default_rng(42)
    dimension = real.shape[1]
    kids = []
    for _ in range(100):
        r = real[rng.choice(len(real), size=50, replace=False)]
        f = fake[rng.choice(len(fake), size=50, replace=False)]
        rr = (r @ r.T / dimension + 1) ** 3
        ff = (f @ f.T / dimension + 1) ** 3
        rf = (r @ f.T / dimension + 1) ** 3
        kids.append(
            (rr.sum() - np.trace(rr)) / (50 * 49)
            + (ff.sum() - np.trace(ff)) / (50 * 49)
            - 2 * rf.mean()
        )
    return {
        "fid": max(float(fid), 0.0),
        "kid": float(np.mean(kids)),
        "kid_std": float(np.std(kids, ddof=1)),
    }


def main():
    output = Path("/outputs")
    paths = sorted((output / "generated").glob("*.png"))
    if len(paths) != 100:
        raise ValueError(f"Expected 100 OmniArt samples, found {len(paths)}")
    weights = Inception_V3_Weights.IMAGENET1K_V1
    model = inception_v3(weights=weights)
    model.aux_logits = False
    model.AuxLogits = None
    model.fc = torch.nn.Identity()
    model.eval().cuda()

    real = features(reference_images(), model, weights.transforms())
    generated = []
    for path in paths:
        with Image.open(path) as image:
            generated.append(image.convert("RGB"))
    fake = features(generated, model, weights.transforms())
    result = {
        "reference_count": len(real),
        "generated_count": len(fake),
        **distribution_scores(real, fake),
    }
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
