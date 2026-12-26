"""Measure full-frame, per-image RGB PSNR on 4× reconstructed portraits."""

import argparse
import json
import math
from importlib import import_module
from pathlib import Path

import numpy as np
from PIL import Image

from evaluation.commons_portraits.data import references


def main(model_package="tianyi.models"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    infer = import_module(f"{model_package}.{args.model}.infer")
    config = json.loads(
        (
            Path(__file__).resolve().parents[2]
            / "tianyi/models"
            / args.model
            / "config.json"
        ).read_text()
    )
    side = config["portrait_reference_size"]
    inference_args = config.get("portrait_inference_args", {})
    model = infer.load_model()
    scores = []
    with (args.output_dir / "images.jsonl").open("w") as rows:
        for position, portrait in references():
            target = portrait.resize((side, side), Image.Resampling.BICUBIC)
            low = target.resize((side // 4, side // 4), Image.Resampling.BICUBIC)
            seed = 42 + position
            output = infer.upscale(model, low, seed, **inference_args)
            if output.size != target.size:
                raise ValueError(
                    f"Unexpected reconstruction size {output.size} for portrait {position}"
                )
            diff = np.asarray(output, dtype=np.float64) - np.asarray(
                target, dtype=np.float64
            )
            mse = float(np.mean(diff**2))
            psnr = 10 * math.log10(255**2 / mse) if mse else math.inf
            name = f"{position:03d}.png"
            output.save(args.output_dir / name)
            rows.write(
                json.dumps({"image": name, "seed": seed, "mse": mse, "psnr_db": psnr})
                + "\n"
            )
            scores.append(psnr)
    metrics = {"count": len(scores), "mean_psnr_db": sum(scores) / len(scores)}
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
