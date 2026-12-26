"""Generate video using the LTX-Video 0.9.7 depth control adapter."""

import subprocess
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

from tianyi.models.ltx_iclora_control import crop_reference, run_control_workflow


def prepare_depth_clips(requests, folder, config, *, ffmpeg="ffmpeg"):
    weights = snapshot_download(**config["depth_estimator"])
    processor = AutoImageProcessor.from_pretrained(weights, use_fast=False)
    model = AutoModelForDepthEstimation.from_pretrained(weights).eval().to("cpu")
    torch.set_num_threads(4)
    controls = []
    for index, request in enumerate(requests):
        image = crop_reference(request["image"])
        inputs = processor(images=image, return_tensors="pt")
        with torch.inference_mode():
            predicted = model(**inputs).predicted_depth
            depth = (
                F.interpolate(
                    predicted.unsqueeze(1),
                    size=(512, 906),
                    mode="bicubic",
                    align_corners=False,
                )[0, 0]
                .float()
                .numpy()
            )
        low, high = np.percentile(depth, (2, 98))
        if high <= low or not np.isfinite((low, high)).all():
            raise ValueError(f"Invalid depth range for {request['image']}")
        gray = np.rint(np.clip((depth - low) / (high - low), 0, 1) * 255).astype(
            np.uint8
        )
        frame = folder / f"depth-{index:03d}.png"
        clip = frame.with_suffix(".mp4")
        Image.fromarray(gray).convert("RGB").save(frame)
        subprocess.run(
            [
                ffmpeg,
                "-v",
                "error",
                "-y",
                "-loop",
                "1",
                "-framerate",
                "24",
                "-i",
                frame,
                "-frames:v",
                "17",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                "0",
                "-pix_fmt",
                "yuv444p",
                clip,
            ],
            check=True,
        )
        controls.append((None, clip))
    return controls


if __name__ == "__main__":
    run_control_workflow(Path(__file__).resolve().parent, __doc__, prepare_depth_clips)
