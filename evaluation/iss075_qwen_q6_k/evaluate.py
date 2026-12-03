"""Evaluate two-layer reconstruction on ten NASA ISS075 photographs."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity

from evaluation.nasa_iss075_sr.data import source_photos


def score_layers(original, folder):
    with (
        Image.open(folder / "layer_00.png") as bottom,
        Image.open(folder / "layer_01.png") as top,
    ):
        layers = bottom.convert("RGBA"), top.convert("RGBA")
    size = layers[0].size
    target = np.asarray(
        original.convert("RGB").resize(size, Image.Resampling.LANCZOS),
        dtype=np.float64,
    )
    scores = {}
    for matte in ("black", "white"):
        canvas = Image.new("RGBA", size, matte)
        for layer in layers:
            canvas = Image.alpha_composite(canvas, layer)
        composed = np.asarray(canvas.convert("RGB"), dtype=np.float64)
        error = target - composed
        mse = np.mean(error**2)
        scores[f"{matte}_matte"] = {
            "mae_rgb_normalized": float(np.mean(np.abs(error)) / 255.0),
            "psnr_rgb_data_range_255": float(10 * np.log10(255.0**2 / mse))
            if mse
            else float("inf"),
            "ssim_rgb_11x11_sigma1_5": float(
                structural_similarity(
                    target,
                    composed,
                    channel_axis=2,
                    data_range=255.0,
                    gaussian_weights=True,
                    sigma=1.5,
                    use_sample_covariance=False,
                    win_size=11,
                )
            ),
        }
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/qwen_layered_q6_k")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    if not args.score_only:
        from tianyi.models.qwen_image_layered_q6_k.infer import decompose, load_pipeline

        pipeline, sampling = load_pipeline()

    scores = []
    for position, path in enumerate(source_photos()):
        seed = 42 + position
        folder = args.output_dir / f"{position:02d}_seed{seed}"
        with Image.open(path) as original:
            if not args.score_only:
                decompose(pipeline, sampling, original, seed, folder)
            scores.append(
                {"image": path.name, "seed": seed, **score_layers(original, folder)}
            )
    primary = float(
        np.mean([row["black_matte"]["mae_rgb_normalized"] for row in scores])
    )
    result = {"mae_rgb_normalized": primary, "samples": scores}
    (args.output_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(primary)


if __name__ == "__main__":
    main()
