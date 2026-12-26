"""Score the full AniGAN testA set with Inception pool3 FID and KID."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor

from evaluation.anigan_test.evaluate import SHARD_SIZE, SHARDS
from evaluation.anigan_test.reference import fetch_full_test_a
from evaluation.pytorch_fid_features import (
    frechet_distance,
    load_inception,
    polynomial_kid,
)


@torch.inference_mode()
def features(model, paths, device):
    vectors = []
    for start in range(0, len(paths), 32):
        batch = []
        for path in paths[start : start + 32]:
            with Image.open(path) as image:
                batch.append(to_tensor(image.convert("RGB")))
        vectors.append(model(torch.stack(batch).to(device))[0].flatten(1).cpu().numpy())
    return np.concatenate(vectors)


def main(device="cuda", kid_device="cuda"):
    output = Path("/outputs")
    generated_paths = [
        output / "generated" / str(shard) / f"{index:04d}.png"
        for shard in range(SHARDS)
        for index in range(SHARD_SIZE)
    ]
    reference_paths = fetch_full_test_a(output / "references")
    model = load_inception(device)
    fake = features(model, generated_paths, device)
    real = features(model, reference_paths, device)
    np.savez_compressed(output / "features.npz", generated=fake, reference=real)
    fid = frechet_distance(fake, real)
    kid, kid_std = polynomial_kid(fake, real, subset_size=400, device=kid_device)
    result = {
        "fid": fid,
        "kid": kid,
        "kid_std": kid_std,
        "generated_count": len(fake),
        "reference_count": len(real),
    }
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    main(args.device, args.device)
