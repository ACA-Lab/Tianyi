"""Score StableSR Turbo on the 96 paired Commons portraits."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from evaluation.commons_portraits.data import references
from tianyi.platforms.MUXI_C500.stablesr_turbo.infer import restore_portraits


def evaluate(output):
    with TemporaryDirectory(dir=output) as directory:
        inputs = Path(directory) / "inputs"
        inputs.mkdir()
        restored = Path(directory) / "restored"
        for position, image in references():
            low = image.resize((128, 128), Image.Resampling.BICUBIC)
            low.save(inputs / f"{position:03d}.png")
        restore_portraits(inputs, restored)
        rows = []
        for position, reference in references():
            name = f"{position:03d}.png"
            path = restored / name
            with Image.open(path) as image:
                prediction = np.asarray(image.convert("RGB"))
            target = np.asarray(reference)
            rows.append(
                {
                    "image": name,
                    "seed": 42 + position,
                    "psnr_db": peak_signal_noise_ratio(
                        target, prediction, data_range=255
                    ),
                    "ssim": structural_similarity(
                        target, prediction, data_range=255, channel_axis=-1, win_size=7
                    ),
                }
            )
            path.replace(output / name)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    rows = evaluate(args.output_dir)
    with (args.output_dir / "images.jsonl").open("w") as stream:
        for row in rows:
            print(json.dumps(row), file=stream)
    metrics = {
        "count": len(rows),
        "mean_psnr_db": np.mean([row["psnr_db"] for row in rows]),
        "mean_ssim": np.mean([row["ssim"] for row in rows]),
    }
    report = json.dumps(metrics, indent=2)
    (args.output_dir / "metrics.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
