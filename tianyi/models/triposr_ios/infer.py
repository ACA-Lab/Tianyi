"""Reconstruct a PLY mesh with the TripoSR-iOS ONNX encoder and decoder."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import trimesh
from huggingface_hub import snapshot_download
from PIL import Image
from skimage.measure import marching_cubes
from torch.nn.functional import grid_sample

GRID_SIZE = 64
PROVIDER = "CUDAExecutionProvider"


def checkpoint_dir():
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    return Path(snapshot_download(**config))


def load_model():
    import onnxruntime as ort

    model = checkpoint_dir()
    sessions = [
        ort.InferenceSession(str(model / f"triposr_{name}.onnx"), providers=[PROVIDER])
        for name in ("encoder", "decoder")
    ]
    if any(PROVIDER not in session.get_providers() for session in sessions):
        raise RuntimeError("TripoSR-iOS requires the CUDA ONNX Runtime provider")
    return sessions


def encoder_pixels(image_path):
    with Image.open(image_path) as source:
        image = source.convert("RGB").resize((512, 512))
    return np.asarray(image, dtype=np.float32).transpose(2, 0, 1)[None] / 255


def encode(encoder, image_path):
    return encoder.run(None, {"input_image": encoder_pixels(image_path)})[0]


@torch.inference_mode()
def decode(decoder, codes):
    planes = torch.from_numpy(codes).to("cuda")
    axis = torch.linspace(-1, 1, GRID_SIZE, device="cuda")
    coordinates = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), -1)
    densities = []
    for batch in coordinates.reshape(-1, 3).split(16384):
        features = []
        for plane, axes in zip(planes.unbind(1), [(0, 1), (0, 2), (1, 2)]):
            uv = batch[:, list(axes)].reshape(1, -1, 1, 2)
            samples = grid_sample(plane, uv, mode="bilinear", align_corners=True)
            features.append(samples.squeeze(-1).permute(0, 2, 1))
        inputs = torch.cat(features, dim=-1).float().cpu().numpy()
        output = decoder.run(None, {"triplane_features": inputs})[0]
        densities.append(output[..., 0].reshape(-1))
    return np.concatenate(densities).reshape((GRID_SIZE,) * 3)


def export_mesh(model, image_path, output):
    encoder, decoder = model
    save_mesh(decode(decoder, encode(encoder, image_path)), output)


def save_mesh(density, output):
    level = float(np.quantile(density, 0.75))
    if not density.min() < level < density.max():
        raise ValueError("The density grid does not contain an extractable surface")
    vertices, faces, _, _ = marching_cubes(density, level=level)
    mesh = trimesh.Trimesh(
        vertices=vertices / (GRID_SIZE - 1) * 2 - 1, faces=faces, process=False
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(output)


def main(load=load_model):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export_mesh(load(), args.image, args.output)


if __name__ == "__main__":
    main()
