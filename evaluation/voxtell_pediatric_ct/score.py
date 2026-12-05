"""Compute per-organ volumetric Dice for the fixed Pediatric-CT-SEG case."""

import json
import statistics
from pathlib import Path

import nibabel as nib
import numpy as np

LABELS = ("liver", "right kidney")
MASKS = ("liver.nii.gz", "kidney_right.nii.gz")


def dice(prediction_path, reference_path):
    prediction = nib.load(prediction_path)
    reference = nib.load(reference_path)
    if prediction.shape != reference.shape or not np.allclose(
        prediction.affine, reference.affine, atol=1e-4
    ):
        raise ValueError(
            f"Prediction and reference have different geometry: {prediction_path}"
        )
    predicted_mask = np.asanyarray(prediction.dataobj) > 0
    reference_mask = np.asanyarray(reference.dataobj) > 0
    predicted_voxels = int(predicted_mask.sum())
    reference_voxels = int(reference_mask.sum())
    return {
        "dice": float(
            2
            * np.count_nonzero(predicted_mask & reference_mask)
            / (predicted_voxels + reference_voxels)
        ),
        "pred_voxels": predicted_voxels,
        "gt_voxels": reference_voxels,
    }


def main():
    root = Path("/outputs")
    rows = []
    for label, mask in zip(LABELS, MASKS, strict=True):
        predicted = root / "predictions" / f"ct_{label.replace(' ', '_')}.nii.gz"
        rows.append({"organ": label, **dice(predicted, root / "case" / mask)})
    report = {
        "sample_count": 1,
        "mean_dice": statistics.mean(row["dice"] for row in rows),
        "per_organ": rows,
    }
    output = json.dumps(report, indent=2) + "\n"
    (root / "metrics.json").write_text(output)
    print(output, end="")


if __name__ == "__main__":
    main()
