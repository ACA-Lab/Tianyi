"""Reconstruct a mesh with TriplaneGaussian and Point-E's SDF decoder."""

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import pooch
import torch
from huggingface_hub import hf_hub_download, snapshot_download
from image_preprocess.utils import (
    image_preprocess,
    pred_bbox,
    resize_image,
    sam_init,
    sam_out_nosave,
)
from infer import TGS
from PIL import Image
from point_e.models.configs import MODEL_CONFIGS, model_from_config
from point_e.util.pc_to_mesh import marching_cubes_mesh
from point_e.util.point_cloud import PointCloud
from tgs.data import CustomImageOrbitDataset
from tgs.utils.config import load_config
from tgs.utils.misc import todevice

DEVICE = torch.device("cuda:0")
CAMERA_DISTANCE = 1.9
SOURCE = Path("/opt/tianyi/triplanegaussian")
CONFIG = Path(__file__).with_name("config.json")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def preprocess(predictor, image_path, output, seed):
    set_seed(seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(image_path) as image:
        image = resize_image(image, 512)
    foreground = sam_out_nosave(predictor, image.convert("RGB"), pred_bbox(image))
    image_preprocess(foreground, str(output), lower_contrast=False, rescale=True)


def load_tgs(checkpoint, dino, *, device=DEVICE):
    config = load_config(str(SOURCE / "config.yaml"))
    config.system.image_tokenizer.pretrained_model_name_or_path = dino
    config.system.pointcloud_generator.image_tokenizer.pretrained_model_name_or_path = (
        dino
    )
    config.data.num_workers = 0
    config.data.cond_camera_distance = CAMERA_DISTANCE
    config.data.eval_camera_distance = CAMERA_DISTANCE
    model = TGS(cfg=config.system)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(state["state_dict"], strict=True)
    return model.to(device), config.data


@torch.inference_mode()
def generate_points(model, data_config, image, seed, *, device=DEVICE):
    set_seed(seed)
    data_config.image_list = [str(image)]
    dataset = CustomImageOrbitDataset(data_config)
    batch = todevice(dataset.collate([dataset[0]]), device=device)
    return model.pointcloud_generator(batch)["points"][0].cpu().numpy()


def export_mesh(sdf, points, output):
    mesh = marching_cubes_mesh(
        PointCloud(coords=points, channels={}),
        sdf,
        batch_size=4096,
        grid_size=128,
        side_length=1.02,
        fill_vertex_channels=True,
        progress=False,
    )
    with output.open("wb") as stream:
        mesh.write_ply(stream)


def reconstruct(samples, *, device=DEVICE):
    config = json.loads(CONFIG.read_text())
    torch.set_num_threads(4)
    backend = torch.get_device_module(device)
    cache = Path(torch.hub.get_dir()).parent / "triplanegaussian"
    os.environ.setdefault("U2NET_HOME", str(cache / "u2net"))
    predictor = sam_init(pooch.retrieve(**config["sam"], path=cache), 0)
    rgba_paths = []
    for image, output, seed in samples:
        rgba = output.with_suffix(".png")
        preprocess(predictor, image, rgba, seed)
        rgba_paths.append(rgba)
    del predictor
    backend.empty_cache()

    model, data_config = load_tgs(
        hf_hub_download(**config["checkpoint"]),
        snapshot_download(**config["dino"]),
        device=device,
    )
    clouds = [
        generate_points(model, data_config, rgba, seed, device=device)
        for (_, _, seed), rgba in zip(samples, rgba_paths, strict=True)
    ]
    del model
    backend.empty_cache()

    sdf_path = pooch.retrieve(**config["sdf"], path=cache)
    sdf = model_from_config(MODEL_CONFIGS["sdf"], device).eval()
    sdf.load_state_dict(torch.load(sdf_path, map_location="cpu", weights_only=True))
    for (_, output, _), points in zip(samples, clouds, strict=True):
        export_mesh(sdf, points, output)


def main(*, run=reconstruct):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run([(args.image, args.output_dir / "mesh.ply", args.seed)])


if __name__ == "__main__":
    main()
