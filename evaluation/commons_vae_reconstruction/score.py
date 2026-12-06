"""Score full-frame portrait reconstruction and paired polynomial KID."""

import argparse
import json
from importlib import import_module
from pathlib import Path

import numpy as np

from evaluation.clean_fid.paired import score_paired_files
from evaluation.commons_portraits.data import references
from evaluation.imagenet_vq_reconstruction.score import reconstruction_metrics


def main(*, model_package="tianyi.models"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    infer = import_module(f"{model_package}.{args.model}.infer")
    model = infer.load_model()
    source_dir, output_dir = (
        args.output_dir / role for role in ("reference", "reconstructed")
    )
    source_dir.mkdir(exist_ok=True)
    output_dir.mkdir(exist_ok=True)
    targets, outputs, scores = [], [], []
    with (args.output_dir / "per_image.jsonl").open("w") as stream:
        for position, target in references():
            output = infer.reconstruct(model, target)
            name = f"{position:03d}.png"
            target.save(source_dir / name)
            output.save(output_dir / name)
            targets.append(str(source_dir / name))
            outputs.append(str(output_dir / name))
            mse, psnr, ssim = reconstruction_metrics(
                np.asarray(target), np.asarray(output)
            )
            scores.append((mse, psnr, ssim))
            stream.write(
                json.dumps({"image": name, "mse": mse, "psnr_db": psnr, "ssim": ssim})
                + "\n"
            )
    del model
    kid = score_paired_files((targets, outputs), args.output_dir / "kid_features.npz")
    mse, psnr, ssim = np.mean(scores, axis=0)
    metrics = {
        "count": len(scores),
        "mean_mse_rgb": float(mse),
        "mean_psnr_db": float(psnr),
        "mean_ssim": float(ssim),
        "paired_kid": kid,
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
