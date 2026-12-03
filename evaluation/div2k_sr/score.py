"""Evaluate an image super-resolution model on the DIV2K validation split."""

import argparse
import json
import math
from contextlib import ExitStack
from importlib import import_module
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image
from torch.nn.functional import conv2d

BASE_URL = "https://data.vision.ee.ethz.ch/cvl/DIV2K"
ARCHIVES = {
    "DIV2K_valid_HR.zip": "20dd31fd84d777bc1cf5d6b7654a3f569c0aec74458ae094122ad1d0489900fc",
    "DIV2K_valid_LR_bicubic_X4.zip": "a50a5d1c4b88de4e8d300d8fb2b904c52fe93b2b298a4899697760d7cbb6d553",
}


def archive(name):
    path = Path(torch.hub.get_dir()) / "datasets" / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(
            f"{BASE_URL}/{name}", str(path), hash_prefix=ARCHIVES[name]
        )
    return ZipFile(path)


def image_pairs(scale):
    with ExitStack() as files:
        hr = files.enter_context(archive("DIV2K_valid_HR.zip"))
        lr = (
            files.enter_context(archive("DIV2K_valid_LR_bicubic_X4.zip"))
            if scale == 4
            else None
        )
        for number in range(801, 901):
            name = f"{number:04d}"
            with (
                hr.open(f"DIV2K_valid_HR/{name}.png") as member,
                Image.open(member) as image,
            ):
                target = image.convert("RGB")
            if lr is None:
                low = target.resize(
                    (target.width // 2, target.height // 2), Image.Resampling.BICUBIC
                )
            else:
                with (
                    lr.open(f"DIV2K_valid_LR_bicubic/X4/{name}x4.png") as member,
                    Image.open(member) as image,
                ):
                    low = image.convert("RGB")
            yield name, low, target


def rgb_metrics(output, reference, border):
    pred, target = (
        np.asarray(image)[border:-border, border:-border]
        for image in (output, reference)
    )
    mse = np.mean((pred.astype(np.float64) - target.astype(np.float64)) ** 2)
    psnr = 10 * math.log10(255**2 / mse) if mse else math.inf
    x, y = (
        torch.from_numpy(a.astype(np.float32)).permute(2, 0, 1).unsqueeze(0)
        for a in (pred, target)
    )
    axis = torch.arange(11, dtype=torch.float32) - 5
    weights = torch.exp(-axis.square() / (2 * 1.5**2))
    weights /= weights.sum()
    window = torch.outer(weights, weights).view(1, 1, 11, 11).repeat(3, 1, 1, 1)
    mx, my = conv2d(x, window, groups=3), conv2d(y, window, groups=3)
    vx = conv2d(x * x, window, groups=3) - mx * mx
    vy = conv2d(y * y, window, groups=3) - my * my
    cov = conv2d(x * y, window, groups=3) - mx * my
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    ssim = ((2 * mx * my + c1) * (2 * cov + c2)) / (
        (mx * mx + my * my + c1) * (vx + vy + c2)
    )
    return psnr, ssim.mean().item()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    infer = import_module(f"tianyi.models.{args.model}.infer")
    torch.set_num_threads(8)
    processor, model = infer.load_model()
    scale = model.config.upscale
    rows = []
    with (args.output_dir / "images.jsonl").open("w") as scores:
        for name, low, target in image_pairs(scale):
            result = infer.upscale(processor, model, low)
            result.save(args.output_dir / f"{name}.png")
            psnr, ssim = rgb_metrics(result, target, scale)
            row = {"image": name, "psnr_rgb_db": psnr, "ssim_rgb": ssim}
            scores.write(json.dumps(row) + "\n")
            rows.append(row)
    metrics = {
        key: float(np.mean([r[key] for r in rows]))
        for key in ("psnr_rgb_db", "ssim_rgb")
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
