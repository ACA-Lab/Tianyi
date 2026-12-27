"""Score estimated relative depth against the authored scene layers."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.stats import spearmanr
from torch.nn.functional import interpolate
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

from evaluation.synthetic_depth.prepare import SCENES, SIZE

ESTIMATOR = "depth-anything/Depth-Anything-V2-Small-hf"
REVISION = "5426e4f0f36572d16453bbda7a8389317b1bef99"


def read_gray(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("L"))


def rank_correlation(target, prediction):
    return float(
        spearmanr(target.astype(np.float64), prediction.astype(np.float64)).statistic
    )


@torch.inference_mode()
def score(output, *, zoe=False, device="cuda:0"):
    options = {"use_fast": False} if zoe else {}
    processor = AutoImageProcessor.from_pretrained(
        ESTIMATOR, revision=REVISION, **options
    )
    model = (
        AutoModelForDepthEstimation.from_pretrained(
            ESTIMATOR, revision=REVISION, use_safetensors=True
        )
        .to(device)
        .eval()
    )
    predictions = output / "estimated_depth"
    predictions.mkdir(exist_ok=True)
    conditions = output / "conditions"
    rows = []
    for scene in json.loads(SCENES.read_text()):
        scene_id = scene["id"]
        with Image.open(output / "generated" / f"{scene_id}.png") as image:
            inputs = processor(images=image.convert("RGB"), return_tensors="pt")
        prediction = model(**inputs.to(device)).predicted_depth
        prediction = (
            interpolate(
                prediction.unsqueeze(1),
                size=(SIZE, SIZE),
                mode="bicubic",
                align_corners=False,
            )[0, 0]
            .float()
            .cpu()
            .numpy()
        )
        reference = read_gray(conditions / f"{scene_id}_depth.png")
        target = (
            read_gray(conditions / f"{scene_id}_zoe_depth.png")
            if zoe
            else reference.astype(np.float32) / 255
        )
        mask = read_gray(conditions / f"{scene_id}_foreground_mask.png") > 0
        normalized = (prediction - prediction.min()) / max(
            float(np.ptp(prediction)), 1e-8
        )
        Image.fromarray(np.rint(normalized * 65535).astype(np.uint16)).save(
            predictions / f"{scene_id}_estimated_depth.png"
        )
        row = {
            "sample_id": scene_id,
            "spearman_rho_foreground": rank_correlation(target[mask], prediction[mask]),
            "spearman_rho_all_pixels": rank_correlation(
                target.ravel(), prediction.ravel()
            ),
        }
        if zoe:
            row["spearman_rho_foreground_vs_authored"] = rank_correlation(
                reference[mask], prediction[mask]
            )
            row["spearman_rho_zoe_vs_authored"] = rank_correlation(
                reference[mask], target[mask]
            )
        rows.append(row)

    result = {"sample_count": len(rows), "samples": rows}
    metrics = {
        "primary": "spearman_rho_foreground",
        "secondary": "spearman_rho_all_pixels",
    }
    if zoe:
        metrics["authored_reference"] = "spearman_rho_foreground_vs_authored"
        metrics["zoe_condition_quality_check"] = "spearman_rho_zoe_vs_authored"
    for name, field in metrics.items():
        values = [row[field] for row in rows]
        result[f"{name}_mean"] = float(np.nanmean(values))
        result[f"{name}_std_across_scenes"] = float(np.nanstd(values, ddof=1))
    summary = json.dumps(result, indent=2)
    (output / "metric_summary.json").write_text(summary + "\n")
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zoe", action="store_true")
    score(Path("/outputs"), zoe=parser.parse_args().zoe)
