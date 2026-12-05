"""Render scene-linear HDR images from RenderFormer HDF5 scenes."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from huggingface_hub import snapshot_download
from renderformer import RenderFormerRenderingPipeline


@torch.inference_mode()
def render(pipe, path, resolution):
    with h5py.File(path, "r") as scene:
        inputs = {
            key: torch.from_numpy(np.asarray(scene[key], dtype=np.float32))[None].cuda()
            for key in ("triangles", "texture", "vn", "c2w", "fov")
        }
    inputs["fov"] = inputs["fov"].unsqueeze(-1)
    inputs["mask"] = torch.ones(
        inputs["triangles"].shape[:2], dtype=torch.bool, device="cuda"
    )
    image = pipe(**inputs, resolution=resolution, torch_dtype=torch.float16)
    return image[0, 0].float().cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", nargs="+", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(42)
    pipe = RenderFormerRenderingPipeline.from_pretrained(
        snapshot_download(**config["checkpoint"])
    )
    pipe.to(torch.device("cuda"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for scene in args.scene:
        hdr = render(pipe, scene, config["resolution"])
        np.save(args.output_dir / f"{scene.stem}.npy", hdr)


if __name__ == "__main__":
    main()
