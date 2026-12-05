"""Compare surface normals derived from the original DPT Hybrid depth outputs."""

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, DPTForDepthEstimation

MODEL = "Intel/dpt-hybrid-midas"
REVISION = "11eaf7a1cf4bd70740697dbc216f98980c0aeb03"


def normal_map(depth):
    relative = depth - depth.min()
    span = relative.max()
    if span <= 0:
        raise ValueError("The DPT depth map is constant")
    relative /= span
    x = cv2.Sobel(depth, cv2.CV_32F, 1, 0, ksize=3)
    y = cv2.Sobel(depth, cv2.CV_32F, 0, 1, ksize=3)
    x[relative < 0.4] = 0
    y[relative < 0.4] = 0
    z = np.ones_like(x) * np.pi * 2.0
    vectors = np.stack([x, y, z], axis=2)
    vectors /= np.linalg.norm(vectors, axis=2, keepdims=True)
    rgb = np.clip(vectors * 127.5 + 127.5, 0, 255).astype("uint8")
    return Image.fromarray(rgb).resize((512, 512), Image.Resampling.LANCZOS)


def mean_cosine(condition, prediction):
    source = np.asarray(condition, dtype=np.float32) / 127.5 - 1
    output = np.asarray(prediction, dtype=np.float32) / 127.5 - 1
    source_norm = np.linalg.norm(source, axis=2)
    output_norm = np.linalg.norm(output, axis=2)
    valid = (source_norm > 0.1) & (output_norm > 0.1)
    cosine = (source * output).sum(axis=2) / np.maximum(source_norm * output_norm, 1e-8)
    return {"score": float(cosine[valid].mean()), "valid_pixels": int(valid.sum())}


class DptNormals:
    def __init__(self, *, device="cuda:0", use_fast=None):
        self.device = device
        self.processor = AutoImageProcessor.from_pretrained(
            MODEL, revision=REVISION, use_fast=use_fast
        )
        self.estimator = (
            DPTForDepthEstimation.from_pretrained(
                MODEL, revision=REVISION, use_safetensors=False
            )
            .to(device)
            .eval()
        )

    @torch.inference_mode()
    def predict(self, image):
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        depth = self.estimator(**inputs).predicted_depth[0].float().cpu().numpy()
        return normal_map(depth)

    def make_condition(self, image, _seed):
        return self.predict(image.resize((512, 512), Image.Resampling.BILINEAR))

    def score(self, condition, generated):
        return mean_cosine(condition, self.predict(generated))
