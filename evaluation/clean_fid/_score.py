"""Score 100 generated images against the archived real-image subset or FFHQ statistics."""

import argparse
import json
import tempfile
from pathlib import Path

import cleanfid
import torch
from cleanfid import fid
from PIL import Image

from evaluation.clean_fid._reference import (
    anime_faces_zip,
    architecture_photos,
    celeba_hq_faces,
    cifar_test,
    few_shot_anime_faces,
    golden_retriever,
    golden_retriever_256,
    hf_parquet_rgb,
    lsun_validation,
    pixel_art_backgrounds,
    pokemon_artwork,
    shoe_photos,
)
from evaluation.clean_fid.aurora import aurora_photos
from evaluation.clean_fid.clinicdb import clinicdb_frames
from evaluation.clean_fid.inaturalist import cat_photos
from evaluation.clean_fid.metrics import prepare_inception, score_folders
from evaluation.commons_portraits.data import references

FFHQ_STATS = "ffhq_clean_trainval70k_256.npz"
FFHQ_SHA256 = "7b519e2f3dca4f5055fe912248348f0b7cd20f1c7861dab791da8e610b87a4a6"


def score_ffhq(generated, batch_size, device):
    folder = Path(cleanfid.__file__).parent / "stats"
    folder.mkdir(exist_ok=True)
    destination = folder / FFHQ_STATS
    cache = Path(torch.hub.get_dir()) / "datasets" / FFHQ_STATS
    if not cache.exists():
        cache.parent.mkdir(exist_ok=True, parents=True)
        torch.hub.download_url_to_file(
            f"https://www.cs.cmu.edu/~clean-fid/stats/{FFHQ_STATS}",
            str(cache),
            hash_prefix=FFHQ_SHA256,
        )
    if not destination.exists():
        destination.symlink_to(cache)
    return float(
        fid.compute_fid(
            str(generated),
            dataset_name="ffhq",
            dataset_res=256,
            dataset_split="trainval70k",
            mode="clean",
            device=torch.device(device),
            batch_size=batch_size,
            num_workers=0,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("/outputs"))
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    protocol = json.loads(args.config.read_text())["evaluation"]
    generated = args.output_dir / "generated"
    if {p.name for p in generated.iterdir()} != {f"{i:04d}.png" for i in range(100)}:
        raise ValueError("Expected the 100 numbered PNGs from the seed-42 evaluation")
    prepare_inception()
    dataset = protocol["reference"]
    batch = protocol["batch_size"]
    device = "cpu" if args.cpu else protocol.get("device", "cpu")
    if dataset == "ffhq_trainval70k":
        score, kid, count = score_ffhq(generated, batch, device), None, 70000
    else:
        with tempfile.TemporaryDirectory() as work:
            working = Path(work)
            reference = working / "images"
            reference.mkdir()
            if dataset == "cifar10_test":
                count = cifar_test(reference)
            elif dataset == "celeba_hq_mask_images":
                count = celeba_hq_faces(reference)
            elif dataset == "modern_architecture":
                count = architecture_photos(reference)
            elif dataset == "cvc_clinicdb":
                count = clinicdb_frames(reference)
            elif dataset == "commons_aurora":
                count = aurora_photos(reference, protocol["reference_size"])
            elif dataset == "ut_zappos":
                count = shoe_photos(reference)
            elif dataset == "pixel_art_backgrounds":
                count = pixel_art_backgrounds(reference)
            elif dataset == "anime_faces_zip":
                count = anime_faces_zip(reference, protocol["reference_count"])
            elif dataset == "few_shot_anime_faces":
                count = few_shot_anime_faces(reference, protocol["reference_size"])
            elif dataset == "wikiart_paintings":
                from evaluation.clean_fid.wikiart import wikiart_paintings

                count = wikiart_paintings(reference)
            elif dataset == "hf_parquet_rgb":
                count = hf_parquet_rgb(
                    reference, protocol["dataset"], protocol["reference_size"]
                )
            elif dataset == "imagenet_golden_retriever_256":
                count = golden_retriever_256(reference)
            elif dataset == "imagenet_golden_retriever":
                count = golden_retriever(reference, protocol["dataset"])
            elif dataset == "pokeapi_first_generation":
                count = pokemon_artwork(reference)
            elif dataset in ("commons2025_portraits", "commons2026_dogs"):
                options = {}
                if dataset == "commons2026_dogs":
                    options = {
                        "sources": Path(__file__).with_name("commons_dogs.jsonl"),
                        "cache_name": "commons2026-dogs",
                        "crop_size": 256,
                        "exif_transpose": True,
                    }
                for position, image in references(**options):
                    image.save(reference / f"{position:03d}.png")
                count = len(list(reference.glob("*.png")))
            elif dataset == "imdb_v2":
                from evaluation.clean_fid.imdb_v2 import mammography_references

                count = mammography_references(reference, working)
            elif dataset == "inaturalist_cats":
                count = cat_photos(reference)
            else:
                count = lsun_validation(reference, protocol["category"], working)
            if count != protocol["reference_count"]:
                raise ValueError(
                    f"Expected {protocol['reference_count']} reference images, got {count}"
                )
            if size := protocol.get("generated_size"):
                resized = working / "generated"
                resized.mkdir()
                for path in sorted(generated.glob("*.png")):
                    with Image.open(path) as image:
                        rgb = image.convert("RGB").resize(
                            (size, size), Image.Resampling.LANCZOS
                        )
                        rgb.save(resized / path.name)
                generated = resized
            score, kid = score_folders(
                generated,
                reference,
                batch_size=batch,
                kid_seed=protocol["kid_seed"],
                device="cpu" if args.cpu else protocol.get("device", "cpu"),
            )
    result = {"fid": score, "kid": kid, "generated": 100, "reference": count}
    (args.output_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
