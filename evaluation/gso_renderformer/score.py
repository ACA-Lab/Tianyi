"""Score the paired linear HDR images and their tone-mapped views."""

import json
from pathlib import Path

import numpy as np
from skimage.metrics import structural_similarity

FIXTURES = Path(__file__).with_name("fixtures.json")


def metrics(reference, prediction):
    if reference.shape != (256, 256, 3) or reference.shape != prediction.shape:
        raise ValueError("RenderFormer scoring requires paired 256 × 256 RGB renders")
    if not (np.isfinite(reference).all() and np.isfinite(prediction).all()):
        raise ValueError("Non-finite HDR render")
    ref, pred = (
        np.maximum(image.astype(np.float64), 0) for image in (reference, prediction)
    )
    ref_log, pred_log = np.log10(1 + ref), np.log10(1 + pred)
    ref_display, pred_display = (
        np.clip(image / np.log10(2), 0, 1) for image in (ref_log, pred_log)
    )
    mse = np.mean((pred_display - ref_display) ** 2)
    return {
        "log10_1p_hdr_mae": float(np.mean(np.abs(pred_log - ref_log))),
        "linear_hdr_mae": float(np.mean(np.abs(pred - ref))),
        "tone_mapped_psnr_db": float(-10 * np.log10(mse)) if mse else float("inf"),
        "tone_mapped_ssim": float(
            structural_similarity(
                ref_display, pred_display, channel_axis=-1, data_range=1.0, win_size=7
            )
        ),
    }


def score(root):
    count = len(json.loads(FIXTURES.read_text()))
    rows = []
    for position in range(count):
        sample = f"{position:04d}"
        ref = np.load(root / "references" / f"{sample}.npy")
        pred = np.load(root / "predictions" / f"{sample}.npy")
        rows.append({"sample_id": sample, **metrics(ref, pred)})
    means = {
        key: float(np.mean([row[key] for row in rows]))
        for key in rows[0]
        if key != "sample_id"
    }
    result = {
        **means,
        "scene_count": count,
        "reference": "Blender 4.0.2 Cycles CPU",
        "samples": rows,
    }
    (root / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(means))


if __name__ == "__main__":
    score(Path("/outputs"))
