"""Render HDR images from RenderFormer HDF5 scenes on MLU590."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch
import torch_mlu  # noqa: F401
from huggingface_hub import snapshot_download
from renderformer import RenderFormerRenderingPipeline

CHECKPOINT = {
    "repo_id": "microsoft/renderformer-v1.1-swin-large",
    "revision": "d45d4531548a809ab8e5eb474cc7d89be3f90b34",
}
DEVICE = "mlu:0"


@torch.inference_mode()
def render(pipeline, path, output):
    with h5py.File(path, "r") as scene:
        inputs = {
            name: torch.as_tensor(
                np.asarray(scene[name], dtype=np.float32), device=DEVICE
            )[None]
            for name in ("triangles", "texture", "vn", "c2w", "fov")
        }
    inputs["fov"] = inputs["fov"][..., None]
    mask = torch.ones(inputs["triangles"].shape[:2], dtype=torch.bool, device=DEVICE)
    image = pipeline(**inputs, mask=mask, resolution=256, torch_dtype=torch.float16)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as file:
        np.save(file, image[0, 0].float().cpu().numpy())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path)
    source.add_argument("--requests", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.requests is not None:
        requests = [json.loads(line) for line in args.requests.read_text().splitlines()]
    elif args.output is not None:
        requests = [{"input": args.input, "output": args.output}]
    else:
        parser.error("--input requires --output")

    torch.backends.mlu.matmul.allow_tf32 = True
    torch.backends.mlu.custom.allow_tf32 = True
    torch.backends.cnnl.allow_tf32 = True
    torch.manual_seed(42)
    model = snapshot_download(
        **CHECKPOINT, allow_patterns=["config.json", "model.safetensors"]
    )
    pipeline = RenderFormerRenderingPipeline.from_pretrained(model)
    pipeline.to(torch.device(DEVICE))
    for row in requests:
        render(pipeline, Path(row["input"]), Path(row["output"]))


if __name__ == "__main__":
    main()
