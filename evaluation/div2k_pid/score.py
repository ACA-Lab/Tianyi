"""Evaluate the four-step PiD decoder on the 100 DIV2K validation pairs."""

import argparse
import json
from importlib import import_module
from pathlib import Path

import numpy as np
from PIL import Image

from evaluation.div2k_seedvr.score import rgb_metrics
from evaluation.div2k_sr.score import archive


def aligned_target(image, lr_size):
    width, height = lr_size
    left, top = width % 16 // 2, height % 16 // 2
    right, bottom = left + width // 16 * 16, top + height // 16 * 16
    return image.convert("RGB").crop((4 * left, 4 * top, 4 * right, 4 * bottom))


def score_images(generated, inputs, output):
    rows = []
    with (
        archive("DIV2K_valid_HR.zip") as targets,
        (output / "images.jsonl").open("w") as log,
    ):
        for index, low in enumerate(inputs):
            name = f"{801 + index:04d}"
            with (
                targets.open(f"DIV2K_valid_HR/{name}.png") as member,
                Image.open(member) as high,
                Image.open(low) as source,
                Image.open(generated / f"{index:08d}_{low.stem}.png") as prediction,
            ):
                target = aligned_target(high, source.size)
                psnr, ssim = rgb_metrics(target, prediction.convert("RGB"))
            rows.append((psnr, ssim))
            log.write(
                json.dumps(
                    {
                        "image": name,
                        "seed": 42 + index,
                        "psnr_rgb_db": psnr,
                        "ssim_rgb": ssim,
                    }
                )
                + "\n"
            )
    psnr = np.mean([row[0] for row in rows])
    ssim = np.mean([row[1] for row in rows])
    metrics = {
        "images": len(rows),
        "mean_psnr_rgb_db": float(psnr),
        "mean_ssim_rgb": float(ssim),
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


def main(model_package="tianyi.models"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["pid_flux_2k"])
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    output = args.output_dir
    infer = import_module(f"{model_package}.{args.model}.infer")

    source_dir = output / "inputs"
    source_dir.mkdir(parents=True, exist_ok=True)
    inputs = []
    manifest = output / "manifest.jsonl"
    with (
        archive("DIV2K_valid_LR_bicubic_X4.zip") as source,
        manifest.open("w") as entries,
    ):
        for number in range(801, 901):
            path = source_dir / f"{number:04d}x4.png"
            path.write_bytes(source.read(f"DIV2K_valid_LR_bicubic/X4/{path.name}"))
            inputs.append(path)
            entries.write(
                json.dumps(
                    {
                        "image": str(path.resolve()),
                        "prompt": "A detailed natural photograph.",
                    }
                )
                + "\n"
            )
    generated = infer.upscale_manifest(manifest, output / "generated")
    score_images(generated, inputs, output)


if __name__ == "__main__":
    main()
