"""Predict LucidFusion coordinate maps from a set of masked views."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from data.mv_input_data import prepare_real_data
from huggingface_hub import snapshot_download
from models.gs_core.stable_diffusion import StableDiffusion
from utils.util import EasyDict

SOURCE = Path("/opt/tianyi/lucidfusion")
CONFIG = Path(__file__).with_name("config.json")


def load_model(config, device):
    weights = snapshot_download(**config["checkpoint"])
    options = EasyDict(yaml.safe_load((SOURCE / "options/demo.yaml").read_text()))
    options.device = device
    options.model_key = weights
    options.input_H, options.input_W = options.input_size
    options.test_input_frames = config["views"]
    return StableDiffusion(options, get_gs_feat=True).eval(), options


@torch.inference_mode()
def pointmaps(model, options, folder, output, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.get_device_module(torch.device(options.device)).manual_seed_all(seed)
    options.data.demo_path = str(folder)
    options.save_path = str(output.parent)
    views, _, _ = prepare_real_data(options)
    inputs = views[0]
    coordinates, _ = model(inputs.rgb_input_map)
    coordinates = torch.cat(coordinates.chunk(options.test_input_frames, dim=-1), dim=1)
    maps = coordinates[0].cpu().numpy()
    masks = inputs.ref_mask_input_map[0, :, 0].cpu().numpy()
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, pointmaps=maps, masks=masks, seed=seed)


def main(device="cuda:0"):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--requests", type=Path, help="JSONL requests")
    source.add_argument("--views", type=Path, help="Directory with images and masks")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.requests:
        requests = [json.loads(line) for line in args.requests.read_text().splitlines()]
    else:
        if args.output is None:
            parser.error("--views requires --output")
        requests = [{"views": args.views, "output": args.output, "seed": args.seed}]
    model, options = load_model(json.loads(CONFIG.read_text()), device)
    for row in requests:
        pointmaps(model, options, Path(row["views"]), Path(row["output"]), row["seed"])


if __name__ == "__main__":
    main()
