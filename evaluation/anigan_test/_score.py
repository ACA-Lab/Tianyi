"""Score the frozen AniGAN testA subset with PyTorch FID and cubic KID."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
import torch
from PIL import Image
from pytorch_fid.fid_score import calculate_frechet_distance
from torchvision.transforms.functional import to_tensor

from evaluation.clean_fid.metrics import kid_subset_scores
from evaluation.pytorch_fid_features import load_inception
from evaluation.zip_members import download_member

DATASET_URL = (
    "https://drive.usercontent.google.com/download"
    "?id=1Exc6QumR2r0aFUtfHOdAgle4F4I9zwF3&export=download&confirm=t"
)


def fetch_references(folder):
    manifest = json.loads(Path(__file__).with_name("references.json").read_text())

    def fetch(item):
        name, member = item
        with requests.Session() as session:
            return download_member(
                session,
                f"{DATASET_URL}&offset={member['offset']}",
                name,
                member,
                folder,
            )

    with ThreadPoolExecutor(max_workers=8) as executor:
        return list(executor.map(fetch, manifest.items()))


@torch.inference_mode()
def features(paths, model):
    vectors = []
    for path in paths:
        with Image.open(path) as image:
            pixels = to_tensor(image.convert("RGB")).unsqueeze(0).cuda()
        vectors.append(model(pixels)[0].flatten().cpu().numpy())
    return np.stack(vectors)


def main():
    output = Path("/outputs")
    generated_paths = sorted((output / "generated").glob("*.png"))
    if len(generated_paths) != 100:
        raise ValueError(f"Expected 100 anime faces, found {len(generated_paths)}")
    reference_paths = fetch_references(output / "references")
    evaluator = load_inception("cuda")
    generated = features(generated_paths, evaluator)
    reference = features(reference_paths, evaluator)
    fid = calculate_frechet_distance(
        generated.mean(0),
        np.cov(generated, rowvar=False),
        reference.mean(0),
        np.cov(reference, rowvar=False),
    )
    kid = kid_subset_scores(
        generated.astype(np.float64),
        reference.astype(np.float64),
        subset_size=80,
        num_subsets=100,
        seed=42,
    )
    result = {
        "fid": float(fid),
        "kid": float(kid.mean()),
        "kid_std": float(kid.std(ddof=1)),
        "generated_count": len(generated),
        "reference_count": len(reference),
    }
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
