"""Score the fixed 100-class ImageNet validation sample with CPU Clean-FID."""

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
from evaluation.imagenet_reference import prepare_references


def main():
    output = Path("/outputs")
    manifest = json.loads(Path(__file__).with_name("references.json").read_text())
    generated = sorted((output / "generated").glob("*.png"))
    names = [
        f"sample_{index:03d}_seed{42 + index}_label{row['label']:04d}.png"
        for index, row in enumerate(manifest["references"])
    ]
    if [path.name for path in generated] != names:
        raise ValueError("Generated images must match all 100 frozen labels and seeds")
    references = prepare_references(output / "references", manifest)
    prepare_inception()
    np.random.seed(42)
    device = torch.device("cpu")
    extractor = build_feature_extractor("clean", device=device, use_dataparallel=False)
    fake, real = (
        get_files_features(
            [str(path) for path in paths],
            model=extractor,
            num_workers=0,
            batch_size=32,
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
