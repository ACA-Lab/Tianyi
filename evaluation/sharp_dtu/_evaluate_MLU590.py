"""Calibrate on the source depth and score the held-out target view."""

import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sharp.utils.color_space import linearRGB2sRGB

from evaluation.dtu_training import fetch_dataset
from tianyi.platforms.MLU_590.sharp_coreml_cuda.infer import DEVICE, reconstruct
from tianyi.platforms.MLU_590.sharp_coreml_cuda.render import render

PROTOCOL = Path(__file__).with_name("protocol.json")


def read_camera(path):
    lines = path.read_text().splitlines()
    start = lines.index("extrinsic") + 1
    extrinsics = np.array(
        [line.split() for line in lines[start : start + 4]], dtype=np.float32
    )
    start = lines.index("intrinsic") + 1
    intrinsics = np.eye(4, dtype=np.float32)
    intrinsics[:3, :3] = np.array(
        [line.split() for line in lines[start : start + 3]], dtype=np.float32
    )
    return extrinsics, intrinsics


def read_depth(path):
    with path.open("rb") as stream:
        if stream.readline().strip() != b"Pf":
            raise ValueError(f"Expected single-channel depth: {path}")
        width, height = map(int, stream.readline().split())
        endian = "<" if float(stream.readline()) < 0 else ">"
        depth = np.fromfile(stream, dtype=endian + "f4").reshape(height, width)
    return depth[::-1]


def render_view(gaussians, extrinsics, intrinsics, size):
    return render(
        gaussians.mean_vectors[0],
        gaussians.quaternions[0],
        gaussians.singular_values[0],
        gaussians.opacities[0],
        gaussians.colors[0],
        torch.from_numpy(extrinsics).to(DEVICE),
        torch.from_numpy(intrinsics).to(DEVICE),
        width=size[0],
        height=size[1],
    )


@torch.inference_mode()
def score(root):
    data = root / "dataset"
    config = json.loads(PROTOCOL.read_text())
    fetch_dataset(config["dataset"], config["files"], data)
    source, target = config["source"], config["target"]
    source_pose, source_intrinsics = read_camera(data / source["camera"])
    target_pose, target_intrinsics = read_camera(data / target["camera"])
    depth = read_depth(data / source["depth"])

    camera_lines = (data / source["camera"]).read_text().splitlines()
    focal = 4 * float(camera_lines[camera_lines.index("intrinsic") + 1].split()[0])
    gaussians, _ = reconstruct(data / source["image"], focal, seed=42)
    source_render = render_view(
        gaussians,
        np.eye(4, dtype=np.float32),
        source_intrinsics,
        depth.shape[::-1],
    )
    pred = source_render.depth[0, 0].cpu().numpy()
    alpha = source_render.alpha[0, 0].cpu().numpy()
    valid = (depth > 0) & np.isfinite(pred) & (pred > 0) & (alpha > 0.1)
    if not valid.any():
        raise ValueError("No valid source pixels for scale calibration")
    scale = float((depth[valid] * pred[valid]).sum() / (pred[valid] ** 2).sum())

    relative_pose = target_pose @ np.linalg.inv(source_pose)
    relative_pose[:3, 3] *= 1.0 / scale
    target_intrinsics[:2] *= 4
    with Image.open(data / target["image"]) as image:
        reference = np.array(image.convert("RGB"), dtype=np.float32)
    height, width = reference.shape[:2]
    prediction = render_view(
        gaussians, relative_pose, target_intrinsics, (width, height)
    )
    rgb = linearRGB2sRGB(prediction.color[0]).clamp(0, 1)
    pixels = (255 * rgb.permute(1, 2, 0).cpu().numpy()).astype(np.uint8)
    Image.fromarray(pixels).save(root / "target_render.png")
    alpha = prediction.alpha[0, 0].cpu().numpy()
    np.save(root / "alpha.npy", alpha)
    mask = alpha > 0.1
    if not mask.any():
        raise ValueError("No target pixels pass the alpha threshold")
    mse = np.mean((pixels.astype(np.float32)[mask] - reference[mask]) ** 2)
    metrics = {
        "psnr_alpha_gt_0p1": 10.0 * math.log10(255.0**2 / max(float(mse), 1e-12)),
        "alpha_coverage": float(mask.mean()),
        "source_scale_mm_per_sharp_unit": scale,
        "source_valid_pixels": int(valid.sum()),
    }
    (root / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    score(Path("/outputs"))
