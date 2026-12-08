"""Score the 100 LaikaDream images against 35 frozen Wikimedia dog crops."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import requests
from PIL import Image, ImageOps

MANIFEST = Path(__file__).with_name("references.json")
ARCHIVED_CROP = "002.png"


def references(directory, archived_crop):
    rows = json.loads(MANIFEST.read_text())
    with requests.Session() as session:
        session.headers["User-Agent"] = (
            "Tianyi-Evaluation/1.0 (https://github.com/ACA-Lab/Tianyi)"
        )
        for row in rows:
            name = row["filename"]
            use_archived = name == ARCHIVED_CROP and archived_crop is not None
            if use_archived:
                with Image.open(archived_crop) as source:
                    image = source.convert("RGB")
            else:
                response = session.get(row["download"], timeout=60)
                response.raise_for_status()
                with Image.open(io.BytesIO(response.content)) as source:
                    image = ImageOps.exif_transpose(source).convert("RGB")
                if "crop_xywh" in row:
                    x, y, width, height = row["crop_xywh"]
                    image = image.crop((x, y, x + width, y + height)).resize(
                        (256, 256), Image.Resampling.LANCZOS
                    )
            digest = row["archived_rgb_sha256" if use_archived else "rgb_sha256"]
            if hashlib.sha256(image.tobytes()).hexdigest() != digest:
                raise ValueError(f"Reference crop {name} differs from the fixture")
            image.save(directory / name)
    return len(rows)


def score(output, archived_crop):
    from evaluation.clean_fid.metrics import prepare_inception, score_folders

    generated = output / "generated"
    images = sorted(generated.glob("*.png"))
    if len(images) != 100:
        raise ValueError(f"Expected 100 generated PNGs, found {len(images)}")
    prepare_inception()
    with TemporaryDirectory(prefix="laikadream-reference-") as directory:
        reference = Path(directory)
        count = references(reference, archived_crop)
        fid, kid = score_folders(generated, reference, batch_size=32, kid_seed=42)
    result = {"fid": fid, "kid": kid, "generated": len(images), "reference": count}
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("/outputs"))
    parser.add_argument("--archived-crop", type=Path)
    args = parser.parse_args()
    score(args.output_dir, args.archived_crop)


if __name__ == "__main__":
    main()
