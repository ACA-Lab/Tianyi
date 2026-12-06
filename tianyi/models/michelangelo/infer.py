"""Reconstruct a mesh from an image with Michelangelo's image ASLDM."""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import trimesh
from huggingface_hub import snapshot_download
from michelangelo.utils.misc import get_config_from_file, instantiate_from_config
from omegaconf import DictConfig, ListConfig
from omegaconf.base import ContainerMetadata, Metadata
from omegaconf.nodes import AnyNode


def load_model(config, device="cuda"):
    checkpoint = Path(snapshot_download(**config["checkpoint"]))
    clip = snapshot_download(**config["clip"])
    architecture = get_config_from_file(
        str(checkpoint / "configs/image_cond_diffuser_asl/image-ASLDM-256.yaml")
    ).model
    architecture.params.first_stage_config.params.aligned_module_cfg.params.clip_model_version = clip
    architecture.params.cond_stage_config.params.version = clip
    architecture.params.cond_stage_config.params.device = device
    model = instantiate_from_config(architecture)
    # The original Lightning checkpoint embeds its OmegaConf config and scalar metadata.
    with torch.serialization.safe_globals(
        [
            list,
            dict,
            int,
            defaultdict,
            Any,
            np.dtype,
            np.core.multiarray.scalar,
            np.dtypes.Float64DType,
            DictConfig,
            ListConfig,
            ContainerMetadata,
            Metadata,
            AnyNode,
        ]
    ):
        checkpoint_state = torch.load(
            checkpoint / "checkpoints/image_cond_diffuser_asl/image-ASLDM-256.ckpt",
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )
    model.load_state_dict(checkpoint_state["state_dict"], strict=True)
    return model.to(device).eval()


def reconstruct(images, output, seed=42, *, device="cuda"):
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    model = load_model(config, device)
    pixels = cv2.cvtColor(cv2.imread(str(images["front"])), cv2.COLOR_BGR2RGB)
    image = torch.tensor(pixels).float().div(255).mul(2).sub(1).permute(2, 0, 1)[None]
    with torch.inference_mode():
        meshes = model.sample({"image": image.to(device)}, **config["sampling"])[0]
    mesh = meshes[0]
    output.parent.mkdir(parents=True, exist_ok=True)
    trimesh.Trimesh(mesh.mesh_v, mesh.mesh_f[:, ::-1], process=False).export(output)


def main(reconstruct_mesh=reconstruct):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    reconstruct_mesh({"front": args.image}, args.output, args.seed)


if __name__ == "__main__":
    main()
