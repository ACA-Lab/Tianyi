"""Evaluate FLUX.1 Depth on COCO val2014 with Ascend 910B."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def load_depth():
    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoModelForDepthEstimation

    from evaluation.flux_depth_coco.score import MODEL, REVISION

    model = (
        AutoModelForDepthEstimation.from_pretrained(MODEL, revision=REVISION)
        .to("npu:0")
        .eval()
    )

    @torch.inference_mode()
    def predict(image):
        rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
        batch = torch.from_numpy(rgb.transpose(2, 0, 1)[None]).to("npu:0")
        depth = model(batch).predicted_depth.unsqueeze(1)
        if depth.shape[2:] != batch.shape[2:]:
            depth = torch.nn.functional.interpolate(
                depth, size=batch.shape[2:], mode="bilinear", align_corners=False
            )
        depth = depth.cpu()
        scaled = ((depth - depth.min()) / (depth.max() - depth.min())).clamp(0, 1)
        return [Image.fromarray((scaled[0, 0].numpy() * 255).round().astype(np.uint8))]

    return predict


def evaluate():
    from evaluation.flux_depth_coco.score import main
    from tianyi.platforms.Ascend_910B.flux_control import load_pipeline, sampling

    with sampling():
        main(loader=load_pipeline, depth_loader=load_depth)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["flux_1_depth_dev"])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "coco-ascend910b"
    subprocess.run(
        [
            "bash",
            ROOT / "scripts/run_ascend910b.sh",
            "-c",
            "from evaluation.flux_depth_coco.evaluate_ascend910b import evaluate; evaluate()",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env={
            **os.environ,
            "TIANYI_OUTPUT_DIR": str(output.resolve()),
            "TIANYI_ASCEND_PYTHONPATH": "/opt/flux:/opt/sd1:/opt/wan",
        },
        check=True,
    )
