"""Report mean RGB reconstruction MSE, PSNR and SSIM over the frozen NYUv2 frames."""

import argparse
import json
from importlib import import_module
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import correlate1d

from evaluation.nyuv2 import labeled_frames, rgb_frame
from tianyi.models.emu35_vision_tokenizer.infer import prepare_image


def rgb_metrics(reference, result):
    x, y = (np.asarray(image, dtype=np.float64) for image in (reference, result))
    mse = np.mean((x - y) ** 2)
    psnr = 10 * np.log10(255.0**2 / mse) if mse else 99.0
    x, y = x / 255, y / 255
    kernel = np.exp(-(np.arange(-5, 6, dtype=np.float64) ** 2) / (2 * 1.5**2))
    kernel /= kernel.sum()

    def smooth(image):
        rows = correlate1d(image, kernel, axis=0, mode="mirror")
        return correlate1d(rows, kernel, axis=1, mode="mirror")

    ux, uy = smooth(x), smooth(y)
    vx = np.maximum(smooth(x * x) - ux * ux, 0)
    vy = np.maximum(smooth(y * y) - uy * uy, 0)
    cov = smooth(x * y) - ux * uy
    ssim = ((2 * ux * uy + 0.01**2) * (2 * cov + 0.03**2)) / (
        (ux * ux + uy * uy + 0.01**2) * (vx + vy + 0.03**2)
    )
    return {
        "mse_rgb": float(mse),
        "psnr_db": float(psnr),
        "ssim_rgb": float(ssim.mean()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["emu35_vision_tokenizer"], required=True)
    parser.add_argument(
        "--model-package",
        choices=("tianyi.models", "tianyi.platforms.MLU_590"),
        default="tianyi.models",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    infer = import_module(f"{args.model_package}.{args.model}.infer")
    model = infer.load_model()
    indices = json.loads(Path(__file__).with_name("indices.json").read_text())
    scores = []
    with (
        labeled_frames() as source,
        (args.output_dir / "frames.jsonl").open("w") as log,
    ):
        for index in indices:
            reference = prepare_image(rgb_frame(source, index))
            result, tokens = infer.reconstruct(model, reference)
            result.save(args.output_dir / f"{index:04d}.png")
            np.save(args.output_dir / f"{index:04d}_tokens.npy", tokens)
            row = rgb_metrics(reference, result)
            log.write(json.dumps({"mat_index": index, **row}) + "\n")
            scores.append(row)
    means = {name: float(np.mean([row[name] for row in scores])) for name in scores[0]}
    (args.output_dir / "metrics.json").write_text(json.dumps(means, indent=2) + "\n")
    print(json.dumps(means))


if __name__ == "__main__":
    main()
