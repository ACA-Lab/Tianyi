"""Compute the frozen Clean-FID and polynomial KID on Imageomics butterfly specimens."""

import argparse
import json
import tempfile
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download
from PIL import Image

from evaluation.clean_fid.metrics import prepare_inception, score_folders

DATASET = "imageomics/Curated_GoldStandard_Hoyal_Cuthill"
REVISION = "1494b74b658f2312cb342b0ff1f64eeb5ae8ac0c"


def prepare_reference(output, reference_size, resampling):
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
                            (reference_size, reference_size), resampling
                        ).save(destination)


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
        prepare_reference(
            Path(directory),
            protocol["reference_resize"],
            Image.Resampling[protocol.get("reference_resampling", "BICUBIC")],
        )
        fid_score, kid_score = score_folders(
            generated,
            directory,
            batch_size=protocol["batch_size"],
            kid_seed=protocol["kid_seed"],
        )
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
