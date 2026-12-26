"""Measure exploratory FID and KID with Clean-FID 0.1.35 on the CPU."""

import json
from pathlib import Path

from evaluation.clean_fid.metrics import prepare_inception, score_folders


def main():
    root = Path("/outputs")
    generated, reference = root / "generated", root / "reference"
    if any(len(list(folder.glob("*.png"))) != 100 for folder in (generated, reference)):
        raise ValueError("Expected 100 generated images and 100 reference crops")
    prepare_inception()
    fid, kid = score_folders(generated, reference, batch_size=16, kid_seed=42)
    metrics = {"fid": fid, "kid": kid, "generated": 100, "reference": 100}
    (root / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
