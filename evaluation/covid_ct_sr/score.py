"""Compare restored CT slices and their bicubic baseline with the released JPEGs."""

import argparse
import json
import math
import zipfile
from importlib import import_module
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

ARCHIVE = "https://zenodo.org/api/records/20149264/files/COVID-19%20Lung%20CT%20Image%20Database.zip/content"
SHA256 = "fc12ae991566b37be0976ac107c9e095effcc5921e2cdb06bfaf408627ce8b0a"
PREFIX = "COVID19/aOriginal_image_GGO-PI_PP/"


def slices():
    cache = Path(torch.hub.get_dir()) / "datasets" / "covid-ct-20149264.zip"
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(ARCHIVE, str(cache), hash_prefix=SHA256)
    with zipfile.ZipFile(cache) as archive:
        for index in range(100):
            image_id = 1 + index * 2307 // 99
            with (
                archive.open(f"{PREFIX}{image_id}.jpg") as stream,
                Image.open(stream) as source,
            ):
                yield image_id, source.convert("L")


def gaussian(pixels):
    return cv2.GaussianBlur(pixels, (11, 11), 1.5, borderType=cv2.BORDER_REFLECT)


def scores(ref, output):
    ref, output = (np.asarray(im)[4:-4, 4:-4] for im in (ref, output))
    mse = np.mean((ref.astype(np.float64) - output.astype(np.float64)) ** 2)
    psnr = 10 * math.log10(255**2 / mse) if mse else math.inf
    a, b = ref.astype(np.float32), output.astype(np.float32)
    ma, mb = gaussian(a), gaussian(b)
    va, vb = gaussian(a * a) - ma * ma, gaussian(b * b) - mb * mb
    cov = gaussian(a * b) - ma * mb
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    ssim = ((2 * ma * mb + c1) * (2 * cov + c2)) / (
        (ma * ma + mb * mb + c1) * (va + vb + c2)
    )
    return psnr, float(ssim[5:-5, 5:-5].mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--ascend910b", action="store_true")
    args = parser.parse_args()
    package = "tianyi.platforms.Ascend_910B" if args.ascend910b else "tianyi.models"
    infer = import_module(f"{package}.{args.model}.infer")
    model = infer.load_model()
    results = []
    with (args.output_dir / "slices.jsonl").open("w") as rows:
        for number, target in slices():
            low = target.resize((55, 55), Image.Resampling.BICUBIC)
            output = infer.upscale(model, low)
            output.save(args.output_dir / f"{number:04d}.png")
            psnr, ssim = scores(target, output)
            base_psnr, base_ssim = scores(
                target, low.resize(target.size, Image.Resampling.BICUBIC)
            )
            record = {
                "psnr_db": psnr,
                "ssim": ssim,
                "bicubic_psnr_db": base_psnr,
                "bicubic_ssim": base_ssim,
            }
            rows.write(json.dumps({"slice": number, **record}) + "\n")
            results.append(record)
    summary = {
        "count": len(results),
        **{key: float(np.mean([r[key] for r in results])) for key in results[0]},
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
