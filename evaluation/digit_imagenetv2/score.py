"""Score 1,000 DiGIT outputs against the disjoint ImageNetV2 references."""

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms.functional import to_tensor

from evaluation.clean_fid.metrics import kid_subset_scores
from evaluation.pytorch_fid_features import frechet_distance, load_inception

COUNT = 1000


class Images(Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            return to_tensor(
                image.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
            )


@torch.inference_mode()
def features(model, paths, device):
    loader = DataLoader(
        Images(paths), batch_size=32, num_workers=4, pin_memory=device == "cuda"
    )
    return np.concatenate(
        [
            model(batch.to(device, non_blocking=True))[0]
            .flatten(1)
            .cpu()
            .numpy()
            .astype(np.float64)
            for batch in loader
        ]
    )


def main(device="cuda"):
    root = Path("/outputs")
    generated = sorted((root / "generated").glob("*_pred.png"))
    reference = sorted(
        path for path in (root / "reference").glob("*/*") if path.is_file()
    )
    if {path.name for path in generated} != {
        f"{index}_pred.png" for index in range(COUNT)
    }:
        raise ValueError(f"Expected {COUNT} numbered DiGIT images")
    if len(reference) != COUNT:
        raise ValueError(f"Expected {COUNT} ImageNetV2 references")

    model = load_inception(device)
    gen = features(model, generated, device)
    ref = features(model, reference, device)
    kid = kid_subset_scores(gen, ref, subset_size=500, num_subsets=100, seed=42)
    result = {
        "fid": frechet_distance(gen, ref),
        "kid_mean": float(kid.mean()),
        "kid_std": float(kid.std(ddof=1)),
        "generated_count": len(generated),
        "reference_count": len(reference),
    }
    (root / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
