"""Score EasyVolcap's saved floating-point render using its upstream metrics."""

import json
from pathlib import Path

import numpy as np
import torch
from easyvolcap.utils.metric_utils import psnr, ssim


def main():
    output = Path("/outputs")
    with np.load(output / "generated/render_arrays.npz", allow_pickle=False) as arrays:
        prediction = arrays["prediction"]
        reference = arrays["reference"]
    if prediction.shape != (1, 128, 160, 3) or reference.shape != prediction.shape:
        raise ValueError("Expected one 128×160 RGB prediction and reference")
    predicted = torch.from_numpy(prediction).to("mlu")
    target = torch.from_numpy(reference).to("mlu")
    metrics = {
        "psnr": psnr(predicted, target),
        "ssim": ssim(predicted, target),
        "target_view": 23,
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
