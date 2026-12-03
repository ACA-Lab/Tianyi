"""Compute the historical CPU Clean-FID and KID for 100 class-conditioned samples."""

import argparse
import json
from pathlib import Path

from evaluation.clean_fid.metrics import prepare_inception, score_folders


def score(output, batch_size=32):
    generated, reference = output / "generated", output / "reference"
    for folder, suffix in ((generated, "png"), (reference, "jpg")):
        if {p.name for p in folder.iterdir()} != {
            f"{i:03d}.{suffix}" for i in range(100)
        }:
            raise ValueError(f"Expected 100 numbered {suffix} images in {folder}")
    prepare_inception()
    fid, kid = score_folders(generated, reference, batch_size=batch_size, kid_seed=42)
    metrics = {"generated": 100, "reference": 100, "fid": fid, "kid": kid}
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=32)
    score(Path("/outputs"), parser.parse_args().batch_size)
