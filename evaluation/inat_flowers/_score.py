"""Score the frozen flower set with CPU Clean-FID Inception features."""

import json
from pathlib import Path

import numpy as np
import torch
from cleanfid.fid import (
    build_feature_extractor,
    fid_from_feats,
    get_files_features,
    kernel_distance,
)

from evaluation.clean_fid.metrics import prepare_inception


def main():
    output = Path("/outputs")
    generated = sorted((output / "generated").glob("*.png"))
    references = sorted((output / "references").glob("*.png"))
    if len(generated) != 100 or len(references) != 100:
        raise ValueError("Expected 100 generated images and 100 flower references")
    np.random.seed(42)
    prepare_inception()
    device = torch.device("cpu")
    model = build_feature_extractor("clean", device=device, use_dataparallel=False)
    fake, real = (
        get_files_features(
            [str(path) for path in paths],
            model=model,
            num_workers=0,
            batch_size=16,
            device=device,
            mode="clean",
        )
        for paths in (generated, references)
    )
    result = {
        "fid": float(fid_from_feats(fake, real)),
        "kid": float(
            kernel_distance(fake, real, num_subsets=100, max_subset_size=1000)
        ),
        "generated_count": len(fake),
        "reference_count": len(real),
    }
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
