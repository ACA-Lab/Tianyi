"""Score full-frame RGB PSNR on 100 reconstructed 256 × 256 DIV2K crops."""

import argparse
import json
import math
from importlib import import_module
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from evaluation.div2k_sr.score import archive


def main(*, model_package="tianyi.models"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    infer = import_module(f"{model_package}.{args.model}.infer")
    torch.set_num_threads(4)
    model = infer.load_model()
    scores = []
    with (
        archive("DIV2K_valid_HR.zip") as images,
        (args.output_dir / "images.jsonl").open("w") as rows,
    ):
        for number in range(801, 901):
            name = f"{number:04d}.png"
            with (
                images.open(f"DIV2K_valid_HR/{name}") as member,
                Image.open(member) as source,
            ):
                x, y = (source.width - 256) // 2, (source.height - 256) // 2
                target = source.convert("RGB").crop((x, y, x + 256, y + 256))
            low = target.resize((64, 64), Image.Resampling.BICUBIC)
            result = infer.upscale(model, low)
            result.save(args.output_dir / name)
            pixels, reference = (
                np.asarray(img, dtype=np.float32) / 255 for img in (result, target)
            )
            mse = float(np.mean((pixels - reference) ** 2))
            psnr = 10 * math.log10(1 / mse) if mse else math.inf
            rows.write(
                json.dumps({"image": name, "mse": mse, "psnr_rgb_db": psnr}) + "\n"
            )
            scores.append(psnr)
    metrics = {"count": len(scores), "mean_psnr_db": sum(scores) / len(scores)}
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
