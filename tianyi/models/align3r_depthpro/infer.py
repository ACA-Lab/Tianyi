"""Fuse Apple Depth Pro priors with a pair of RGB views using Align3R."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import depth_pro
import numpy as np
import torch
from depth_pro.depth_pro import DEFAULT_MONODEPTH_CONFIG_DICT
from dust3r.image_pairs import make_pairs
from dust3r.inference import inference
from dust3r.model import AsymmetricCroCo3DStereo
from dust3r.utils.image import load_images
from huggingface_hub import snapshot_download
from torch.nn import functional as F


def depth_priors(views, paths, checkpoint, device):
    path = Path(torch.hub.get_dir()) / "checkpoints" / "depth_pro.pt"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(
            checkpoint["url"], str(path), hash_prefix=checkpoint["sha256"]
        )
    config = replace(DEFAULT_MONODEPTH_CONFIG_DICT, checkpoint_uri=str(path))
    model, transform = depth_pro.create_model_and_transforms(
        config=config, device=device
    )
    model.eval()
    for view, image in zip(views, paths):
        rgb, _, focal_length = depth_pro.load_rgb(str(image))
        depth = model.infer(transform(rgb), f_px=focal_length)["depth"].float()
        depth = F.interpolate(
            depth[None, None], size=(224, 224), mode="bilinear", align_corners=False
        )
        view["pred_depth"] = torch.cat((depth, depth, depth), dim=1).permute(0, 2, 3, 1)


@torch.inference_mode()
def infer_scene(paths, device="cuda"):
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    views = load_images([str(path) for path in paths], size=224, verbose=False)
    depth_priors(views, paths, config["depth_pro"], device)
    pairs = make_pairs(views, scene_graph="complete", symmetrize=True)
    model_dir = snapshot_download(
        **config["checkpoint"], allow_patterns=["config.json", "model.safetensors"]
    )
    model = AsymmetricCroCo3DStereo.from_pretrained(model_dir).to(device).eval()
    result = inference(pairs, model, device, batch_size=1, verbose=False)["pred1"]
    return {
        "points": result["pts3d"].float().cpu().numpy(),
        "confidence": result["conf"].float().cpu().numpy(),
    }


def main(predict=infer_scene):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", type=Path, required=True)
    parser.add_argument("--second", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    arrays = predict([args.first, args.second])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **arrays)


if __name__ == "__main__":
    main()
