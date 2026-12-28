"""Render and score eight bidirectional ETH3D relief pairs with SHARP."""

import argparse
import json
from pathlib import Path

import lpips
import numpy as np
import torch
from DISTS_pytorch import DISTS
from PIL import Image

from evaluation.eth3d_scene_depth.data import source_file
from tianyi.models.apple_sharp.infer import DEVICE, load_model, predict

FIXTURES = Path(__file__).with_name("pairs.json")
SCENE = "relief/undistorded_images"
DISTS_WEIGHTS = (
    "https://raw.githubusercontent.com/dingkeyan93/DISTS/"
    "1267d8cb626c98706db3697422701c56a85ebf2e/DISTS_pytorch/weights.pt"
)


def rotation(q):
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def read_camera(device):
    camera_path = Path(source_file(f"{SCENE}/cameras.txt"))
    fields = next(
        line.split()
        for line in camera_path.read_text().splitlines()
        if line and not line.startswith("#")
    )
    width, height = map(int, fields[2:4])
    fx, fy, cx, cy = map(float, fields[4:8])
    intrinsics = torch.tensor(
        [[[fx, 0, cx, 0], [0, fy, cy, 0], [0, 0, 1, 0], [0, 0, 0, 1]]],
        device=device,
        dtype=torch.float32,
    )
    return width, height, cx, cy, intrinsics


def read_poses():
    file = Path(source_file(f"{SCENE}/images.txt"))
    lines = [line for line in file.read_text().splitlines() if not line.startswith("#")]
    poses = {}
    for line in lines[::2]:
        fields = line.split(maxsplit=9)
        name = Path(fields[9]).name
        poses[name] = (
            rotation(tuple(map(float, fields[1:5]))),
            np.array(fields[5:8], dtype=float),
        )
    return poses


def camera_transform(source, target, device):
    r_source, t_source = source
    r_target, t_target = target
    relative = r_target @ r_source.T
    pose = np.eye(4, dtype=np.float32)
    pose[:3, :3] = relative
    pose[:3, 3] = t_target - relative @ t_source
    return torch.from_numpy(pose[None]).to(device)


@torch.inference_mode()
def render_pairs(
    pairs,
    images,
    output,
    device,
    *,
    predict_image=predict,
    renderer=None,
    render_device=None,
):
    render_device = render_device or device
    width, height, cx, cy, intrinsics = read_camera(render_device)
    poses = read_poses()
    model = load_model(device)
    if renderer is None:
        from sharp.utils.gsplat import GSplatRenderer

        renderer = GSplatRenderer(color_space="linearRGB", background_color="black").to(
            render_device
        )
    paths = {}
    for _, names in pairs:
        for source, target in (names, names[::-1]):
            with Image.open(images[source]) as image:
                pixels = image.convert("RGB").transform(
                    (width, height),
                    Image.Transform.AFFINE,
                    (1, 0, cx - width / 2, 0, 1, cy - height / 2),
                    resample=Image.Resampling.BILINEAR,
                    fillcolor=(0, 0, 0),
                )
            scene = predict_image(model, np.asarray(pixels), 3415.02)
            rendered = renderer(
                scene,
                camera_transform(poses[source], poses[target], render_device),
                intrinsics,
                image_width=width,
                image_height=height,
            )
            rgb = rendered.color[0].permute(1, 2, 0).float().clamp(0, 1).cpu().numpy()
            path = output / f"{Path(source).stem}_to_{Path(target).stem}.png"
            Image.fromarray(np.round(rgb * 255).astype(np.uint8)).save(path)
            paths[source, target] = path
            del scene, rendered
    return paths


def image_tensor(path, device):
    with Image.open(path) as image:
        pixels = np.array(image.convert("RGB"))
    return torch.from_numpy(pixels).to(device).permute(2, 0, 1)[None].float() / 255.0


@torch.inference_mode()
def score_pairs(pairs, images, predicted, device):
    weights = torch.hub.load_state_dict_from_url(
        DISTS_WEIGHTS,
        map_location="cpu",
        file_name="dists-f5e65c96.pt",
        check_hash=True,
        weights_only=True,
    )
    dists = DISTS(load_weights=False).to(device).eval()
    dists.alpha.copy_(weights["alpha"])
    dists.beta.copy_(weights["beta"])
    alex = lpips.LPIPS(net="alex", version="0.1", pretrained=True).to(device).eval()
    scores = []
    for pair_id, names in pairs:
        directions = []
        for source, target in (names, names[::-1]):
            pred = image_tensor(predicted[source, target], device)
            reference = image_tensor(images[target], device)
            directions.append(
                {
                    "source": source,
                    "target": target,
                    "dists": float(dists(pred, reference, batch_average=True)),
                    "lpips": float(alex(pred * 2 - 1, reference * 2 - 1).mean()),
                }
            )
        scores.append(
            {
                "pair_id": pair_id,
                "dists": float(np.mean([row["dists"] for row in directions])),
                "lpips": float(np.mean([row["lpips"] for row in directions])),
                "directions": directions,
            }
        )
    return scores


def main(device=DEVICE, *, render=render_pairs):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("/outputs/eth3d_sharp"))
    output = parser.parse_args().output_dir
    output.mkdir(parents=True, exist_ok=True)
    pairs = json.loads(FIXTURES.read_text())
    names = dict.fromkeys(name for _, pair in pairs for name in pair)
    images = {name: Path(source_file(f"{SCENE}/images/{name}")) for name in names}
    predicted = render(pairs, images, output, device)
    torch.get_device_module(device).empty_cache()
    scores = score_pairs(pairs, images, predicted, device)
    metrics = {
        "metric": "DISTS",
        "value": float(np.mean([row["dists"] for row in scores])),
        "lpips_alex_v0_1": float(np.mean([row["lpips"] for row in scores])),
        "pairs": scores,
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
