"""Depth Anything V2 condition images and relative-depth rank agreement."""

import numpy as np
import torch
from PIL import Image
from scipy.stats import rankdata
from torch.nn.functional import interpolate
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

MODEL = "depth-anything/Depth-Anything-V2-Large-hf"
REVISION = "7581137eff8d4e94f6e796d3baea0e9fa79b22d2"


def resize_depth(depth, size):
    return np.asarray(
        Image.fromarray(depth).resize((size, size), Image.Resampling.BICUBIC)
    )


def depth_condition(depth):
    low, high = np.percentile(depth, [1, 99])
    normalized = np.clip((depth - low) / max(1e-8, float(high - low)), 0, 1)
    return Image.fromarray(np.uint8(np.round(normalized * 255))).convert("RGB")


def spearman(source, generated):
    reference = rankdata(source)
    output = rankdata(generated)
    reference -= reference.mean()
    output -= output.mean()
    norm = np.sqrt(np.dot(reference, reference) * np.dot(output, output))
    return float(np.dot(reference, output) / norm) if norm else 0.0


class RelativeDepth:
    def __init__(self, *, device="cuda:0", use_fast=None):
        torch.set_num_threads(4)
        self.device = device
        options = {} if use_fast is None else {"use_fast": use_fast}
        self.processor = AutoImageProcessor.from_pretrained(
            MODEL, revision=REVISION, **options
        )
        self.estimator = (
            AutoModelForDepthEstimation.from_pretrained(
                MODEL, revision=REVISION, torch_dtype=torch.float32
            )
            .to(device)
            .eval()
        )

    @torch.inference_mode()
    def predict(self, image):
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        raw = self.estimator(**inputs).predicted_depth
        depth = interpolate(
            raw.unsqueeze(1),
            size=(image.height, image.width),
            mode="bicubic",
            align_corners=False,
        )
        values = depth.squeeze().float().cpu().numpy()
        if not np.isfinite(values).all():
            raise ValueError("The depth estimator returned non-finite values")
        return values

    def prepare(self, image, _seed, target):
        raw = self.predict(image)
        depth_condition(resize_depth(raw, 512)).save(target)
        # The metric compares the original float maps before percentile normalization.
        np.save(target.with_suffix(".npy"), resize_depth(raw, 128))

    def score(self, condition_path, generated):
        source = np.load(condition_path.with_suffix(".npy"))
        generated_depth = resize_depth(self.predict(generated), 128)
        return {"score": spearman(source, generated_depth)}
