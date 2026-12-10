"""Score ARPG-XXL against the ImageNetV2 matched-frequency split."""

import argparse
import json
from pathlib import Path

from PIL import Image

from evaluation.arpg_imagenetv2.evaluate import COUNT
from evaluation.imagenetv2_kid.score import extract_reference
from evaluation.pytorch_fid_features import (
    extract_features,
    frechet_distance,
    load_inception,
    polynomial_kid,
)


def patches(paths):
    for path in paths:
        with Image.open(path) as image:
            yield image.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()

    root = Path("/outputs")
    generated_dir = root / "generated"
    expected = {f"{i:05d}.png" for i in range(COUNT)}
    if {path.name for path in generated_dir.glob("*.png")} != expected:
        raise ValueError(f"Expected {COUNT} numbered ARPG images")
    # The archived KID draws indices from the even shard followed by the odd shard.
    generated = [
        generated_dir / f"{index:05d}.png"
        for offset in range(2)
        for index in range(offset, COUNT, 2)
    ]

    reference_dir = root / "reference"
    reference_dir.mkdir(exist_ok=True)
    reference = list(reference_dir.glob("*/*.jpeg"))
    if len(reference) != COUNT:
        extract_reference(reference_dir)
        reference = list(reference_dir.glob("*/*.jpeg"))
    if len(reference) != COUNT:
        raise ValueError(f"Expected {COUNT} ImageNetV2 reference images")
    reference.sort(key=lambda path: (int(path.parent.name), path.name))

    model = load_inception(args.device)
    gen = extract_features(model, patches(generated), 32, device=args.device).astype(
        "float64"
    )
    ref = extract_features(model, patches(reference), 32, device=args.device).astype(
        "float64"
    )
    kid, kid_std = polynomial_kid(gen, ref, device="cpu")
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
