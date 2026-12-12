"""Generate molecular graphs from 64-dimensional latent vectors on MLU590."""

import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import torch
import torch_mlu  # noqa: F401
from huggingface_hub import snapshot_download
from onnx2torch import convert

from tianyi.models.wgan_molecular_graphs.infer import main

CONFIG = (
    Path(__file__).resolve().parents[3] / "models/wgan_molecular_graphs/config.json"
)


def load_generator():
    config = json.loads(CONFIG.read_text())
    snapshot = snapshot_download(
        **config["checkpoint"], allow_patterns=["saved_model.pb", "variables/*"]
    )
    with TemporaryDirectory() as directory:
        path = Path(directory) / "generator.onnx"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "tf2onnx.convert",
                "--saved-model",
                snapshot,
                "--opset",
                "17",
                "--output",
                path,
            ],
            env={
                **os.environ,
                "TF_NUM_INTEROP_THREADS": "1",
                "TF_NUM_INTRAOP_THREADS": "1",
            },
            check=True,
        )
        graph = onnx.load(path)
    return convert(graph).eval().to("mlu:0")


def generate(latents, batch_size):
    torch.backends.mlu.matmul.allow_tf32 = True
    torch.backends.mlu.custom.allow_tf32 = False
    torch.backends.cnnl.allow_tf32 = True
    model = load_generator()
    bonds, atoms = [], []
    with torch.inference_mode():
        for start in range(0, len(latents), batch_size):
            batch = torch.from_numpy(latents[start : start + batch_size]).to("mlu:0")
            adjacency, features = model(batch)
            bonds.append(adjacency.cpu().numpy().argmax(axis=1))
            atoms.append(features.cpu().numpy().argmax(axis=2))
    return np.concatenate(atoms).astype(np.int8), np.concatenate(bonds).astype(np.int8)


if __name__ == "__main__":
    main(generate)
