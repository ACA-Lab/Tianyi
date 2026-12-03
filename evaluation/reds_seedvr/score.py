"""Score the standard and sharp restorations of REDS validation sequence 027."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from evaluation.div2k_seedvr.score import rgb_metrics
from evaluation.reds_seedvr.data import frame_paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("/outputs"))
    args = parser.parse_args()
    references = frame_paths("reference")
    summary = {}
    for variant in ("standard", "sharp"):
        folder = args.output_dir / variant
        scores = []
        with (folder / "frames.jsonl").open("w") as rows:
            for path in references:
                with (
                    Image.open(path) as target,
                    Image.open(folder / path.name) as result,
                ):
                    psnr, ssim = rgb_metrics(target, result)
                scores.append((psnr, ssim))
                rows.write(
                    json.dumps({"frame": path.name, "psnr_db": psnr, "ssim": ssim})
                    + "\n"
                )
        means = np.mean(scores, axis=0)
        medians = np.median(scores, axis=0)
        summary[variant] = {
            "frames": len(scores),
            "mean_psnr_db": float(means[0]),
            "mean_ssim": float(means[1]),
            "median_psnr_db": float(medians[0]),
            "median_ssim": float(medians[1]),
        }
    (args.output_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
