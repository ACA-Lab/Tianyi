"""Measure tri-planar pool3 FID on the reference and generated CT volumes."""

import json
from itertools import islice
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from scipy.linalg import sqrtm
from torch.nn.functional import interpolate
from torchvision.models import Inception_V3_Weights, inception_v3

from evaluation.conflux_lidc.protocol import COUNT, VOLUME_SHAPE

AXES = {"axial": 2, "coronal": 1, "sagittal": 0}
SLICES_PER_PLANE = 10
BATCH_SIZE = 32


def image_slices(paths, axis):
    last = VOLUME_SHAPE[axis] - 1
    indices = np.linspace(round(0.05 * last), round(0.95 * last), SLICES_PER_PLANE)
    indices = indices.round().astype(int)
    for path in paths:
        volume = np.load(path, allow_pickle=False).astype(np.float32)
        if volume.shape != VOLUME_SHAPE or not np.isfinite(volume).all():
            raise ValueError(f"Invalid CT volume {path}")
        for index in indices:
            yield np.clip((volume.take(index, axis=axis) + 1) * 0.5, 0, 1)


@torch.inference_mode()
def features(model, paths, axis):
    images = image_slices(paths, axis)
    channel_mean = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
    channel_std = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
    result = []
    while batch := list(islice(images, BATCH_SIZE)):
        pixels = torch.from_numpy(np.stack(batch))[:, None].repeat(1, 3, 1, 1)
        pixels = interpolate(
            pixels,
            size=(299, 299),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )
        result.append(
            model((pixels - channel_mean) / channel_std).numpy().astype(np.float64)
        )
    return np.concatenate(result)


def fid(reference, generated):
    left = np.cov(reference, rowvar=False)
    right = np.cov(generated, rowvar=False)
    covariance_mean = sqrtm(left @ right)
    if not np.isfinite(covariance_mean).all():
        jitter = np.eye(left.shape[0]) * 1e-6
        covariance_mean = sqrtm((left + jitter) @ (right + jitter))
    if np.iscomplexobj(covariance_mean):
        if np.abs(covariance_mean.imag).max() > 1e-3:
            raise ValueError(
                "FID covariance square root has a large imaginary residual"
            )
        covariance_mean = covariance_mean.real
    delta = reference.mean(axis=0) - generated.mean(axis=0)
    return float(
        delta @ delta + np.trace(left) + np.trace(right) - 2 * np.trace(covariance_mean)
    )


def main():
    torch.set_num_threads(8)
    root = Path("/outputs")
    reference = sorted((root / "reference").glob("*.npy"))
    generated = sorted((root / "generated").glob("conflux_*.npy"))
    if len(reference) != COUNT or len(generated) != COUNT:
        raise ValueError(f"Expected {COUNT} reference and generated CT volumes")

    model = inception_v3(
        weights=None, aux_logits=True, transform_input=False, init_weights=False
    )
    weights = Inception_V3_Weights.IMAGENET1K_V1
    model.load_state_dict(weights.get_state_dict(progress=True, check_hash=True))
    model.fc = torch.nn.Identity()
    model.eval()
    planes = {}
    for name, axis in AXES.items():
        planes[name] = fid(
            features(model, reference, axis), features(model, generated, axis)
        )
        print(f"{name} FID {planes[name]:.6f}", flush=True)
    metrics = {
        "reference_volumes": len(reference),
        "generated_volumes": len(generated),
        "slices_per_volume_per_plane": SLICES_PER_PLANE,
        "planes": planes,
        "tri_planar_fid": mean(planes.values()),
    }
    (root / "metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
