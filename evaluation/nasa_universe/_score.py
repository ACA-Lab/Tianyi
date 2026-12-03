"""Compare FastGAN astronomy images with the frozen NASA observations."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import torch
from cleanfid.fid import get_files_features
from cleanfid.inception_torchscript import InceptionV3W

from evaluation.clean_fid.metrics import kid_subset_scores, prepare_inception


def reference_images(directory):
    rows = json.loads(Path(__file__).with_name("references.json").read_text())
    directory.mkdir(exist_ok=True)

    def save(row):
        with urlopen(row["image_url"], timeout=40) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError(f"Reference image changed: {row['nasa_id']}")
        target = directory / f"{row['nasa_id']}.jpg"
        target.write_bytes(data)
        return str(target)

    with ThreadPoolExecutor(max_workers=8) as pool:
        return sorted(pool.map(save, rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    options = json.loads(args.config.read_text())["evaluation"]
    output = Path("/outputs")
    references = reference_images(output / "reference")
    generated = [str(output / "generated" / f"{i:04d}.png") for i in range(100)]
    prepare_inception()
    torch.set_num_threads(8)
    torch.set_num_interop_threads(4)
    model = InceptionV3W("/tmp", download=False, resize_inside=False).eval()
    device = torch.device("cpu")
    ref, gen = (
        get_files_features(
            images,
            model,
            num_workers=0,
            batch_size=options["batch_size"],
            device=device,
            mode="clean",
        )
        for images in (references, generated)
    )
    kid = kid_subset_scores(
        gen,
        ref,
        subset_size=options["subset_size"],
        num_subsets=options["num_subsets"],
        seed=options["kid_seed"],
    )
    result = {
        "kid": float(kid.mean()),
        "kid_subset_std": float(kid.std(ddof=1)),
        "reference_count": len(ref),
        "generated_count": len(gen),
    }
    np.savez_compressed(output / "features.npz", reference=ref, generated=gen)
    np.save(output / "kid_subset_values.npy", kid)
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
