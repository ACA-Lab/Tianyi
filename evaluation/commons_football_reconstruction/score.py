"""Score the 42 full-resolution reconstructions against the frozen portrait crops."""

import argparse
import json
from importlib import import_module
from pathlib import Path

import numpy as np

from evaluation.commons_portraits.data import references
from evaluation.commons_portraits.score import rgb_metrics

SOURCES = Path(__file__).with_name("sources.jsonl")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--model-package",
        choices=("tianyi.models", "tianyi.platforms.MLU_590"),
        default="tianyi.models",
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    infer = import_module(f"{args.model_package}.{args.model}.infer")
    model = infer.load_model()
    scores = []
    with (args.output_dir / "portraits.jsonl").open("w") as rows:
        for position, target in references(SOURCES, "commons2026-football"):
            output = infer.reconstruct(model, target)
            output.save(args.output_dir / f"{position:03d}.png")
            psnr, ssim = rgb_metrics(target, output)
            rows.write(
                json.dumps({"position": position, "psnr_db": psnr, "ssim": ssim}) + "\n"
            )
            scores.append((psnr, ssim))
    psnr, ssim = np.mean(scores, axis=0)
    summary = {
        "count": len(scores),
        "mean_psnr_db": float(psnr),
        "mean_ssim": float(ssim),
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
