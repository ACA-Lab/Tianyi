"""Reconstruct a mesh with TriplaneGaussian and the Point-E SDF decoder."""

import argparse
import json
import os
import random
from hashlib import file_digest
from pathlib import Path

import numpy as np
import pooch
import torch
from diffusers.utils import import_utils
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image

from tianyi.platforms.MLU_590.precision import set_precision

DEVICE = "mlu:0"
SOURCE = Path("/opt/tianyi/triplanegaussian")
ASSETS = Path(__file__).resolve().parents[3] / "models/triplanegaussian/config.json"
TGS_HASH = "45d2a96f174677b36e48db0044891cc5f6a352538e9cda12688041caae945b15"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def foregrounds(samples, assets, cache):
    from image_preprocess.utils import (
        image_preprocess,
        pred_bbox,
        resize_image,
        sam_init,
        sam_out_nosave,
    )

    u2net = pooch.retrieve(
        url="https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net.onnx",
        known_hash="sha256:8d10d2f3bb75ae3b6d527c77944fc5e7dcd94b29809d47a739a7a728a912b491",
        fname="u2net.onnx",
        path=cache,
    )
    os.environ["U2NET_HOME"] = str(Path(u2net).parent)
    predictor = sam_init(pooch.retrieve(**assets["sam"], path=cache), 0)
    paths = []
    for image, output, seed in samples:
        set_seed(seed)
        rgba = output.with_suffix(".png")
        rgba.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(image) as raw:
            resized = resize_image(raw, 512)
        foreground = sam_out_nosave(
            predictor, resized.convert("RGB"), pred_bbox(resized)
        )
        image_preprocess(foreground, str(rgba), lower_contrast=False, rescale=True)
        paths.append(rgba)
    return paths


def load_tgs(checkpoint, dino):
    from infer import TGS
    from tgs.utils.config import load_config

    with open(checkpoint, "rb") as file:
        digest = file_digest(file, "sha256").hexdigest()
    if digest != TGS_HASH:
        raise ValueError("Unexpected TriplaneGaussian checkpoint SHA-256")
    cfg = load_config(str(SOURCE / "config.yaml"))
    cfg.system.image_tokenizer.pretrained_model_name_or_path = dino
    cfg.system.pointcloud_generator.image_tokenizer.pretrained_model_name_or_path = dino
    cfg.data.num_workers = 0
    cfg.data.cond_camera_distance = 1.9
    cfg.data.eval_camera_distance = 1.9
    model = TGS(cfg=cfg.system)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(state["state_dict"], strict=True)
    return model.to(DEVICE), cfg.data


@torch.inference_mode()
def generate_points(model, cfg, image, seed):
    from tgs.data import CustomImageOrbitDataset
    from tgs.utils.misc import todevice

    set_seed(seed)
    cfg.image_list = [str(image)]
    dataset = CustomImageOrbitDataset(cfg)
    batch = todevice(dataset.collate([dataset[0]]), device=DEVICE)
    return model.pointcloud_generator(batch)["points"][0].cpu().numpy()


def export_meshes(samples, points, checkpoint):
    from point_e.models.configs import MODEL_CONFIGS, model_from_config
    from point_e.util.pc_to_mesh import marching_cubes_mesh
    from point_e.util.point_cloud import PointCloud

    sdf = model_from_config(MODEL_CONFIGS["sdf"], torch.device(DEVICE)).eval()
    sdf.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    for (_, output, _), cloud in zip(samples, points, strict=True):
        mesh = marching_cubes_mesh(
            PointCloud(coords=cloud, channels={}),
            sdf,
            batch_size=4096,
            grid_size=128,
            side_length=1.02,
            fill_vertex_channels=True,
            progress=False,
        )
        with output.open("wb") as file:
            mesh.write_ply(file)


def reconstruct(samples):
    torch.set_num_threads(4)
    set_precision()
    # Both xFormers attention switches are disabled in the upstream config.
    import_utils._xformers_available = False
    cache = Path(torch.hub.get_dir()).parent / "triplanegaussian"
    assets = json.loads(ASSETS.read_text())
    rgba_images = foregrounds(samples, assets, cache)
    torch.mlu.empty_cache()
    model, cfg = load_tgs(
        hf_hub_download(**assets["checkpoint"]), snapshot_download(**assets["dino"])
    )
    points = [
        generate_points(model, cfg, rgba, seed)
        for (_, _, seed), rgba in zip(samples, rgba_images, strict=True)
    ]
    del model
    torch.mlu.empty_cache()
    export_meshes(samples, points, pooch.retrieve(**assets["sdf"], path=cache))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path)
    source.add_argument("--manifest", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.image:
        if args.output_dir is None:
            parser.error("--image requires --output-dir")
        samples = [(args.image, args.output_dir / "mesh.ply", args.seed)]
    else:
        rows = json.loads(args.manifest.read_text())
        samples = [(Path(row["image"]), Path(row["mesh"]), row["seed"]) for row in rows]
    reconstruct(samples)


if __name__ == "__main__":
    main()
