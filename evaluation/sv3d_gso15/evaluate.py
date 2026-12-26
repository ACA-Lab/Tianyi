"""Prepare and score the frozen SV3D_p GSO-15 camera subset."""

import argparse
import hashlib
import io
import json
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

FIXTURES = Path(__file__).with_name("fixtures.json")


def rgba(rgb, depth):
    with Image.open(io.BytesIO(rgb)) as source, Image.open(io.BytesIO(depth)) as mask:
        image = source.convert("RGB")
        image.putalpha(Image.fromarray((np.asarray(mask) > 0).astype(np.uint8) * 255))
        return image


def reference_image(image):
    left, top, right, bottom = image.getbbox(alpha_only=True)
    crop = image.crop((left, top, right, bottom))
    side = image.height
    square = Image.new("RGBA", (side, side))
    square.paste(crop, (side // 2 - crop.width // 2, side // 2 - crop.height // 2))
    resized = square.resize((576, 576), Image.Resampling.LANCZOS)
    white = Image.new("RGBA", resized.size, "white")
    return Image.alpha_composite(white, resized).convert("RGB")


def save_view(archive, key, view, output, reference=False):
    index = view["index"]
    rgb = archive.read(f"{key}/rgb/{index:06d}.png")
    depth = archive.read(f"{key}/depth/{index:06d}.png")
    if (
        hashlib.sha256(rgb).hexdigest() != view["rgb_sha256"]
        or hashlib.sha256(depth).hexdigest() != view["depth_sha256"]
    ):
        raise ValueError(f"Unexpected source pixels for {key} view {index}.")
    image = rgba(rgb, depth)
    if reference:
        image = reference_image(image)
    image.save(output)
    if hashlib.sha256(output.read_bytes()).hexdigest() != view["prepared_sha256"]:
        raise ValueError(f"Unexpected prepared image for {key} view {index}.")


def prepare(work_dir, fixtures):
    import gdown
    import torch

    from evaluation.gso_geometry._dataset import GSO_SHA256, GSO_URL

    cache = Path(torch.hub.get_dir()) / "gso"
    cache.mkdir(parents=True, exist_ok=True)
    dataset = gdown.cached_download(
        GSO_URL,
        path=str(cache / "google_scanned_objects_renderings.zip"),
        hash="sha256:" + GSO_SHA256,
    )
    requests = []
    with ZipFile(dataset) as archive:
        for position, fixture in enumerate(fixtures):
            folder = work_dir / fixture["id"]
            folder.mkdir(parents=True, exist_ok=True)
            image = folder / "input.png"
            save_view(archive, fixture["key"], fixture["input"], image)
            for target in fixture["targets"]:
                save_view(
                    archive,
                    fixture["key"],
                    target,
                    folder / f"target_{target['frame']:02d}.png",
                    reference=True,
                )
            requests.append(
                {
                    "image": str(image),
                    "camera": fixture["camera"],
                    "seed": 42 + position,
                    "output_dir": str(folder),
                }
            )
    (work_dir / "requests.json").write_text(json.dumps(requests, indent=2) + "\n")


def score(work_dir, fixtures):
    import imageio.v2 as imageio
    from skimage.metrics import structural_similarity

    rows = []
    for fixture in fixtures:
        folder = work_dir / fixture["id"]
        frames = np.asarray(imageio.mimread(folder / "generated.mp4"))
        if frames.shape != (21, 576, 576, 3) or frames.dtype != np.uint8:
            raise ValueError(f"Unexpected RGB frame layout for {fixture['id']}.")
        for target in fixture["targets"]:
            index = target["frame"]
            with Image.open(folder / f"target_{index:02d}.png") as image:
                reference = np.asarray(image.convert("RGB"))
            generated = frames[index]
            delta = generated.astype(np.float64) - reference.astype(np.float64)
            mse = float(np.mean(delta * delta))
            rows.append(
                {
                    "sample": fixture["id"],
                    "frame": index,
                    "view_index": target["index"],
                    "PSNR_dB": 10 * math.log10(255**2 / mse) if mse else math.inf,
                    "SSIM": float(
                        structural_similarity(
                            generated,
                            reference,
                            data_range=255,
                            channel_axis=-1,
                            win_size=7,
                        )
                    ),
                    "MAE": float(np.abs(delta).mean()),
                    "RMSE": math.sqrt(mse),
                    "max_abs_error": int(np.abs(delta).max()),
                }
            )
    summary = {
        key: float(np.mean([row[key] for row in rows]))
        for key in ("PSNR_dB", "SSIM", "MAE", "RMSE", "max_abs_error")
    }
    return {"paired_view_count": len(rows), "macro_mean": summary, "views": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "score"])
    parser.add_argument("--work-dir", required=True, type=Path)
    args = parser.parse_args()
    fixtures = json.loads(FIXTURES.read_text())
    if args.command == "prepare":
        prepare(args.work_dir, fixtures)
    else:
        result = score(args.work_dir, fixtures)
        (args.work_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result["macro_mean"], indent=2))


if __name__ == "__main__":
    main()
