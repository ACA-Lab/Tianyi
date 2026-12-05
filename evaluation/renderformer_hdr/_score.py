"""Paired HDR metrics for RenderFormer predictions versus Cycles references."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from skimage.metrics import structural_similarity


def summarize(values):
    x = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(x.mean()),
        "std_population": float(x.std(ddof=0)),
        "median": float(np.median(x)),
        "min": float(x.min()),
        "max": float(x.max()),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--references", type=Path, required=True)
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    recs = json.loads(Path(__file__).with_name("scenes.json").read_text())
    rows = []
    for rec in recs:
        sid = rec["sample_id"]
        ref = np.asarray(np.load(a.references / f"{sid}.npy"), dtype=np.float64)
        pred = np.asarray(np.load(a.predictions / f"{sid}.npy"), dtype=np.float64)
        if ref.shape != pred.shape or ref.ndim != 3 or ref.shape[-1] != 3:
            raise ValueError(f"shape mismatch for {sid}: {ref.shape} vs {pred.shape}")
        if not np.isfinite(ref).all() or not np.isfinite(pred).all():
            raise ValueError(f"non-finite HDR value for {sid}")
        ref = np.maximum(ref, 0.0)
        pred = np.maximum(pred, 0.0)
        ref_log = np.log10(1.0 + ref)
        pred_log = np.log10(1.0 + pred)
        log_mae = float(np.mean(np.abs(pred_log - ref_log)))
        hdr_mae = float(np.mean(np.abs(pred - ref)))
        ref_display = np.clip(ref_log / np.log10(2.0), 0.0, 1.0)
        pred_display = np.clip(pred_log / np.log10(2.0), 0.0, 1.0)
        mse = float(np.mean((pred_display - ref_display) ** 2))
        psnr = float("inf") if mse == 0 else float(-10.0 * np.log10(mse))
        ssim = float(
            structural_similarity(
                ref_display, pred_display, channel_axis=-1, data_range=1.0, win_size=7
            )
        )
        rows.append(
            {
                "sample_id": sid,
                "log10_1p_hdr_mae": log_mae,
                "linear_hdr_mae": hdr_mae,
                "tone_mapped_psnr_db": psnr,
                "tone_mapped_ssim": ssim,
            }
        )
    a.output.mkdir(parents=True, exist_ok=True)
    with (a.output / "per_sample_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    metrics = {
        key: summarize([r[key] for r in rows]) for key in rows[0] if key != "sample_id"
    }
    result = {"paired_scene_count": len(rows), "metrics": metrics}
    (a.output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
