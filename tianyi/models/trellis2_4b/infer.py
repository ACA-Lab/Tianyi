"""Generate a native O-Voxel mesh from one image with TRELLIS.2-4B."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from huggingface_hub import snapshot_download
from PIL import Image

from tianyi.models.modelscope_files import download_files


def load_model(device=None):
    from trellis2.pipelines import Trellis2ImageTo3DPipeline

    config = json.loads(Path(__file__).with_name("config.json").read_text())
    root = Path(snapshot_download(**config["checkpoint"]))
    decoder = Path(snapshot_download(**config["decoder"]))
    image_encoder = download_files(**config["image_encoder"])
    pipeline = json.loads((root / "pipeline.json").read_text())
    args = pipeline["args"]
    for key, value in args["models"].items():
        if key == "sparse_structure_decoder":
            args["models"][key] = str(decoder / "ckpts" / Path(value).name)
        else:
            args["models"][key] = str(root / value)
    args["low_vram"] = True
    args["image_cond_model"]["args"]["model_name"] = str(image_encoder)
    args["rembg_model"] = None
    with TemporaryDirectory() as directory:
        (Path(directory) / "pipeline.json").write_text(json.dumps(pipeline))
        model = Trellis2ImageTo3DPipeline.from_pretrained(directory)
    if device is None:
        model.cuda()
    else:
        model.to(device)
    return model


@torch.inference_mode()
def generate(pipeline, image, output):
    with Image.open(image) as source:
        mesh = pipeline.run(
            source.convert("RGBA"), num_samples=1, seed=42, pipeline_type="512"
        )[0]
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        vertices=mesh.vertices.float().cpu().numpy(),
        faces=mesh.faces.int().cpu().numpy(),
        coords=mesh.coords.int().cpu().numpy(),
        attrs=mesh.attrs.float().cpu().numpy(),
        origin=mesh.origin.float().cpu().numpy(),
        voxel_size=np.array([float(mesh.voxel_size)], dtype=np.float32),
    )


def main(device=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    generate(load_model(device), args.image, args.output)


if __name__ == "__main__":
    main()
