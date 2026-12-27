"""Score the Forza-ia drawing distribution against 100 reference drawings."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

import numpy as np
from PIL import Image
from scipy.linalg import sqrtm

from tianyi.models.forza_ia.infer import generate_drawing, load_decoder

FIXTURE = json.loads(Path(__file__).with_name("fixtures.json").read_text())
SAMPLE_COUNT = 100


def download_references(directory):
    directory.mkdir(parents=True, exist_ok=True)

    def download(record):
        name, digest = record
        path = directory / name
        if path.is_file() and sha256(path.read_bytes()).hexdigest() == digest:
            return path
        with urlopen(FIXTURE["source"] + quote(name), timeout=60) as remote:
            data = remote.read()
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"Unexpected contents for {name}")
        path.write_bytes(data)
        return path

    with ThreadPoolExecutor(max_workers=8) as pool:
        return list(pool.map(download, FIXTURE["references"].items()))


def image_features(path):
    with Image.open(path) as source:
        rgba = source.convert("RGBA")
    canvas = Image.new("RGBA", rgba.size, "white")
    canvas.alpha_composite(rgba)
    rgb = canvas.convert("RGB").resize((64, 64), Image.Resampling.LANCZOS)
    rgb = np.asarray(rgb, dtype=np.float64) / 255
    gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    dx, dy = np.zeros_like(gray), np.zeros_like(gray)
    dx[:, 1:-1] = (gray[:, 2:] - gray[:, :-2]) * 0.5
    dy[1:-1, :] = (gray[2:, :] - gray[:-2, :]) * 0.5
    magnitude = np.hypot(dx, dy)
    orientation = np.mod(np.arctan2(dy, dx), np.pi)

    features = [
        gray[y : y + 8, x : x + 8].mean()
        for y in range(0, 64, 8)
        for x in range(0, 64, 8)
    ]
    bins = np.linspace(0, np.pi, 9)
    for y in range(0, 64, 16):
        for x in range(0, 64, 16):
            cell = np.s_[y : y + 16, x : x + 16]
            hist, _ = np.histogram(
                orientation[cell], bins=bins, weights=magnitude[cell]
            )
            features.extend(hist / (hist.sum() + 1e-8))
    features.extend(
        (
            gray.mean(),
            gray.std(),
            *np.quantile(gray, [0.05, 0.25, 0.5, 0.75, 0.95]),
            magnitude.mean(),
            magnitude.std(),
            (gray < 0.25).mean(),
            (gray < 0.5).mean(),
            (gray > 0.95).mean(),
        )
    )
    return np.asarray(features)


def kernel_distance(first, second):
    dimensions = first.shape[1]
    left = (first @ first.T / dimensions + 1) ** 3
    right = (second @ second.T / dimensions + 1) ** 3
    mixed = (first @ second.T / dimensions + 1) ** 3
    np.fill_diagonal(left, 0)
    np.fill_diagonal(right, 0)
    return (
        left.sum() / (len(first) * (len(first) - 1))
        + right.sum() / (len(second) * (len(second) - 1))
        - 2 * mixed.mean()
    )


def frechet_distance(first, second):
    regularizer = 1e-6 * np.eye(first.shape[1])
    left_cov = np.cov(first, rowvar=False) + regularizer
    right_cov = np.cov(second, rowvar=False) + regularizer
    mean_difference = first.mean(0) - second.mean(0)
    cross = sqrtm(left_cov @ right_cov).real
    return float(
        mean_difference @ mean_difference + np.trace(left_cov + right_cov - 2 * cross)
    )


def evaluate(predictions, references):
    generated = np.stack([image_features(path) for path in predictions])
    real = np.stack([image_features(path) for path in references])
    pooled = np.concatenate((generated, real))
    mean, scale = pooled.mean(0), pooled.std(0)
    scale[scale < 1e-8] = 1
    generated = (generated - mean) / scale
    real = (real - mean) / scale
    rng = np.random.default_rng(20261111)
    bootstrap = [
        kernel_distance(
            generated[rng.integers(0, SAMPLE_COUNT, SAMPLE_COUNT)],
            real[rng.integers(0, SAMPLE_COUNT, SAMPLE_COUNT)],
        )
        for _ in range(1000)
    ]
    return {
        "reference_n": len(real),
        "generated_n": len(generated),
        "fid": frechet_distance(generated, real),
        "kid_unbiased_poly3": float(kernel_distance(generated, real)),
        "kid_bootstrap_mean": float(np.mean(bootstrap)),
        "kid_bootstrap_std": float(np.std(bootstrap, ddof=1)),
        "bootstrap_resamples": len(bootstrap),
    }


def main(*, device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--predictions", type=Path, help="Score existing 000.png through 099.png."
    )
    args = parser.parse_args()
    references = download_references(args.output / "references")
    destination = args.predictions or args.output / "generated"
    predictions = [destination / f"{index:03d}.png" for index in range(SAMPLE_COUNT)]
    if args.predictions is None:
        decoder = load_decoder(device)
        for index, path in enumerate(predictions):
            generate_drawing(decoder, 42 + index, path)
    result = json.dumps(evaluate(predictions, references), indent=2)
    (args.output / "metrics.json").write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    main()
