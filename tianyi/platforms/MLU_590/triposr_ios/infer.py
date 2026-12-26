"""Reconstruct a mesh with the TripoSR-iOS ONNX weights on MLU590."""

import argparse
import json
from pathlib import Path

import onnx
import torch
from huggingface_hub import snapshot_download
from onnx2torch import convert
from onnx2torch.node_converters.registry import add_converter, get_converter
from torch.nn.functional import grid_sample

from tianyi.models.triposr_ios.infer import GRID_SIZE, encoder_pixels, save_mesh
from tianyi.platforms.MLU_590.precision import set_precision

CONFIG = Path(__file__).resolve().parents[3] / "models/triposr_ios/config.json"

add_converter("Resize", 18)(get_converter("Resize", 13))
add_converter("Split", 18)(get_converter("Split", 13))


def load_model(directory, name):
    graph = onnx.load(directory / f"triposr_{name}.onnx")
    for node in graph.graph.node:
        if node.op_type == "Reshape":
            for attr in list(node.attribute):
                if attr.name == "allowzero" and attr.i == 1:
                    node.attribute.remove(attr)
    return convert(graph).eval().to("mlu:0")


@torch.inference_mode()
def reconstruct(image, output):
    directory = Path(snapshot_download(**json.loads(CONFIG.read_text())))
    set_precision()
    encoder = load_model(directory, "encoder")
    decoder = load_model(directory, "decoder")
    scene = encoder(torch.from_numpy(encoder_pixels(image)).to("mlu:0"))[0]

    axis = torch.linspace(-1, 1, GRID_SIZE, device="mlu:0")
    coordinates = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), -1)
    densities = []
    for batch in coordinates.reshape(-1, 3).split(16384):
        grid = torch.stack((batch[:, [0, 1]], batch[:, [0, 2]], batch[:, [1, 2]]))
        sample = grid_sample(scene, grid[:, None], mode="bilinear", align_corners=True)
        features = sample[:, :, 0].permute(2, 0, 1).reshape(1, len(batch), -1)
        densities.append(decoder(features)[..., 0].reshape(-1))
    density = torch.cat(densities).reshape((GRID_SIZE,) * 3).cpu().numpy()
    save_mesh(density, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reconstruct(args.image, args.output)
