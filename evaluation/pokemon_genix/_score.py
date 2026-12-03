"""Score 32-pixel DDPM outputs with the archived PyTorch FID protocol."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import torch
from PIL import Image
from scipy import linalg
from torchvision.transforms.functional import to_tensor

from evaluation.pytorch_fid_features import load_inception

SPRITES_URL = (
    "https://raw.githubusercontent.com/PokeAPI/sprites/"
    "1b3b7c0a538dd2226ae08d0d2f8955125075bbd4/sprites/pokemon/other/home"
)


def sprite_image(url):
    with urlopen(url, timeout=60) as response:
        data = response.read()
    with Image.open(BytesIO(data)) as image:
        sprite = image.convert("RGBA")
    background = Image.new("RGBA", sprite.size, "white")
    background.alpha_composite(sprite)
    return background.convert("RGB").resize((32, 32), Image.Resampling.NEAREST)


def reference_images(directory):
    directory.mkdir(exist_ok=True)
    urls = [
        f"{SPRITES_URL}/{variant}{number}.png"
        for number in range(906, 1026)
        for variant in ("", "shiny/")
    ]
    with ThreadPoolExecutor(max_workers=12) as pool:
        for index, image in enumerate(pool.map(sprite_image, urls)):
            image.save(directory / f"{index:04d}.png")


@torch.inference_mode()
def extract_features(model, directory, batch_size):
    files = sorted(directory.glob("*.png"))
    features = []
    for start in range(0, len(files), batch_size):
        batch = []
        for path in files[start : start + batch_size]:
            with Image.open(path) as image:
                rgb = image.convert("RGB")
                batch.append(to_tensor(rgb))
        features.append(model(torch.stack(batch))[0].flatten(1).cpu().numpy())
    return np.concatenate(features)


def fid_score(generated, reference):
    delta = generated.mean(0) - reference.mean(0)
    gen_cov = np.cov(generated, rowvar=False)
    ref_cov = np.cov(reference, rowvar=False)
    ridge = np.eye(generated.shape[1]) * 1e-6
    root = linalg.sqrtm((gen_cov + ridge) @ (ref_cov + ridge))
    return float(delta @ delta + np.trace(gen_cov + ref_cov - 2 * root.real))


def kid_values(generated, reference):
    rng = np.random.RandomState(42)
    subset_size = 50
    dim = generated.shape[1]
    generated = torch.from_numpy(generated).double()
    reference = torch.from_numpy(reference).double()
    values = []
    for _ in range(100):
        x = generated[rng.choice(len(generated), subset_size, replace=False)]
        y = reference[rng.choice(len(reference), subset_size, replace=False)]
        xx = (x @ x.T / dim + 1) ** 3
        yy = (y @ y.T / dim + 1) ** 3
        xy = (x @ y.T / dim + 1) ** 3
        pairs = subset_size * (subset_size - 1)
        within = (xx.sum() - xx.diag().sum()) / pairs + (
            yy.sum() - yy.diag().sum()
        ) / pairs
        values.append((within - 2 * xy.mean()).item())
    return np.asarray(values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    batch_size = json.loads(args.config.read_text())["evaluation"]["batch_size"]
    output = Path("/outputs")
    reference = output / "reference"
    reference_images(reference)
    model = load_inception("cpu")
    generated_features = extract_features(model, output / "generated", batch_size)
    reference_features = extract_features(model, reference, batch_size)
    if (len(generated_features), len(reference_features)) != (100, 240):
        raise ValueError("Expected 100 generated images and 240 reference sprites")
    kid = kid_values(generated_features, reference_features)
    metrics = {
        "fid": fid_score(generated_features, reference_features),
        "kid_mean": float(kid.mean()),
        "kid_std": float(kid.std(ddof=1)),
        "generated_count": len(generated_features),
        "reference_count": len(reference_features),
    }
    np.savez_compressed(
        output / "features.npz",
        generated=generated_features,
        reference=reference_features,
    )
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
