"""Score the unquantized held-out DTU render with EasyVolcap's formulas."""

import json
from pathlib import Path

import numpy as np
import torch
from skimage.metrics import structural_similarity


def main():
    output = Path("/outputs")
    with np.load(output / "generated/render_arrays.npz", allow_pickle=False) as arrays:
        prediction = arrays["prediction"]
        reference = arrays["reference"]
    if prediction.shape != (1, 128, 160, 3) or reference.shape != prediction.shape:
        raise ValueError("Expected one 128×160 RGB prediction and reference")
    difference = torch.from_numpy(prediction) - torch.from_numpy(reference)
    mse = difference.square().mean().clamp(min=1e-10)
    psnr = (1 / mse).log() * 10 / np.log(10)
    ssim = structural_similarity(
        prediction[0], reference[0], channel_axis=-1, data_range=2.0
    )
    metrics = {"psnr": float(psnr), "ssim": float(ssim), "target_view": 23}
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
