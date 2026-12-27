"""Score LGM renderings of 30 held-out Google Scanned Objects views."""

import argparse
import json
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from core.gs import GaussianRenderer
from PIL import Image

from evaluation.gso_registered_data import rendering_archive, save_checked
from tianyi.models.lgm.infer import DEVICE, camera_pose, generate, load_model

FIXTURES = Path(__file__).with_name("fixtures.json")


def prepare_views(archive, row, directory):
    key = row["object_key"]
    views = row["view_indices"]
    directory.mkdir(parents=True, exist_ok=True)
    fields = (
        [("rgb", "png", i, view) for i, view in enumerate(views)]
        + [("pose", "txt", i, view) for i, view in enumerate(views)]
        + [("depth", "png", 4, views[-1])]
    )
    files = []
    for (kind, ext, index, view), digest in zip(fields, row["sha256"], strict=True):
        path = directory / f"{kind}_{index:02d}.{ext}"
        save_checked(path, archive.read(f"{key}/{kind}/{view:06d}.{ext}"), digest)
        files.append(path)
    return files[:5], files[5:10], files[-1]


def projection(options, device=DEVICE):
    near, far = options.znear, options.zfar
    tangent = math.tan(math.radians(options.fovy) / 2)
    matrix = torch.zeros(4, 4, device=device)
    matrix[0, 0] = matrix[1, 1] = 1 / tangent
    matrix[2, 2] = (far + near) / (far - near)
    matrix[3, 2] = -(far * near) / (far - near)
    matrix[2, 3] = 1
    return matrix


@torch.inference_mode()
def render_view(renderer, gaussians, transform, path, projection_matrix, radius):
    pose = transform @ camera_pose(path, radius, transform.device)
    pose[:3, 1:3] *= -1
    view = torch.inverse(pose).transpose(0, 1)[None]
    camera = (-pose[:3, 3]).reshape(1, 1, 3)
    result = renderer.render(
        gaussians.float(), view[None], (view @ projection_matrix)[None], camera
    )
    return result["image"][0, 0].clamp(0, 1)


def score(render, target, depth):
    height, width = render.shape[-2:]
    with Image.open(target) as image:
        resized = image.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
    gt = TF.to_tensor(resized).to(render.device)
    with Image.open(depth) as image:
        mask = torch.tensor(np.asarray(image) > 0, device=render.device)
    if mask.shape != render.shape[-2:]:
        mask = (
            F.interpolate(
                mask.float()[None, None], size=(height, width), mode="nearest"
            )[0, 0]
            > 0
        )
    mse = (render - gt).square().mean(dim=0)[mask].mean().clamp_min(1e-12)
    return {
        "psnr_db": float(-10 * torch.log10(mse)),
        "foreground_pixels": int(mask.sum()),
    }


def main(*, device=DEVICE, geometry_device=None, renderer_cls=GaussianRenderer):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("/outputs/gso_lgm"))
    output = parser.parse_args().output_dir
    fixtures = json.loads(FIXTURES.read_text())
    geometry_device = geometry_device or device
    model = load_model(device)
    options = model[1]
    renderer = renderer_cls(options)
    matrix = projection(options, geometry_device)
    scores = []
    with ZipFile(rendering_archive()) as archive:
        for index, row in enumerate(fixtures):
            directory = output / f"{index:02d}"
            views, poses, depth = prepare_views(archive, row, directory)
            gaussians, transform = generate(
                model, views[:4], poses[:4], directory / "scene.ply", geometry_device
            )
            image = render_view(
                renderer, gaussians, transform, poses[4], matrix, options.cam_radius
            )
            scores.append(
                {"object_key": row["object_key"], **score(image, views[4], depth)}
            )
            rgb = (image.permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
            Image.fromarray(rgb).save(directory / "heldout.png")
    metrics = {
        "metric": "GSO30 foreground PSNR (dB)",
        "value": sum(row["psnr_db"] for row in scores) / len(scores),
        "objects": scores,
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
