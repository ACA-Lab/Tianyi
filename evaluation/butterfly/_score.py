"""Compute the frozen Clean-FID and polynomial KID on Imageomics butterfly specimens."""

import argparse
import json
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import torch
from cleanfid import fid
from cleanfid.downloads_helper import inception_url
from huggingface_hub import hf_hub_download
from PIL import Image

DATASET = "imageomics/Curated_GoldStandard_Hoyal_Cuthill"
REVISION = "1494b74b658f2312cb342b0ff1f64eeb5ae8ac0c"
INCEPTION_SHA256 = "f58cb9b6ec323ed63459aa4fb441fe750cfe39fafad6da5cb504a16f19e958f4"


def prepare_reference(output, reference_size):
    archive = hf_hub_download(
        DATASET, "Curated_GS_Cuthill.zip", revision=REVISION, repo_type="dataset"
    )
    with zipfile.ZipFile(archive) as source:
        members = [
            name
            for name in source.namelist()
            if name.startswith("Curated_GS_Cuthill/test/") and name.endswith(".png")
        ]
        if len({Path(name).name for name in members}) != 70 or len(members) != 70:
            raise ValueError("Expected 70 uniquely named butterfly test images")
        for name in members:
            destination = output / Path(name).name
            with source.open(name) as file:
                if reference_size is None:
                    destination.write_bytes(file.read())
                else:
                    with Image.open(file) as image:
                        image.convert("RGB").resize(
                            (reference_size, reference_size), Image.Resampling.BICUBIC
                        ).save(destination)


def prepare_inception():
    name = Path(inception_url).name
    cache = Path(torch.hub.get_dir()) / "checkpoints" / name
    if not cache.is_file():
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(
            inception_url, str(cache), hash_prefix=INCEPTION_SHA256
        )
    # Clean-FID 0.1.35 expects the TorchScript weights at this path on Linux.
    path = Path("/tmp") / name
    if not path.exists():
        path.symlink_to(cache)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("/outputs"))
    args = parser.parse_args()
    protocol = json.loads(args.config.read_text())["evaluation"]
    generated = args.output_dir / "generated"
    if {path.name for path in generated.iterdir()} != {
        f"{i:04d}.png" for i in range(100)
    }:
        raise ValueError("Expected the 100 numbered PNGs from the seed-42 evaluation")
    prepare_inception()
    with tempfile.TemporaryDirectory() as directory:
        prepare_reference(Path(directory), protocol["reference_resize"])
        kwargs = dict(
            fdir2=directory,
            mode="clean",
            device=torch.device("cpu"),
            batch_size=protocol["batch_size"],
            num_workers=0,
        )
        np.random.seed(protocol["kid_seed"])
        fid_score = fid.compute_fid(str(generated), **kwargs)
        kid_score = fid.compute_kid(str(generated), **kwargs)
    scores = {
        "fid": float(fid_score),
        "kid": float(kid_score),
        "generated": 100,
        "reference": 70,
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores))


if __name__ == "__main__":
    main()
