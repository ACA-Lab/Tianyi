"""Run the Keras molecular graph generator in FP32 on Ascend 910B."""

import json
from pathlib import Path

import numpy as np
import tensorflow as tf
import torch
from huggingface_hub import snapshot_download

from tianyi.models.wgan_molecular_graphs import infer
from tianyi.platforms.Ascend_910B.device import use_fp32


def load_layers(device):
    config = json.loads(Path(infer.__file__).with_name("config.json").read_text())
    checkpoint = snapshot_download(
        **config["checkpoint"], allow_patterns=["saved_model.pb", "variables/*"]
    )
    reader = tf.train.load_checkpoint(str(Path(checkpoint) / "variables/variables"))

    def tensor(index, name):
        key = f"layer_with_weights-{index}/{name}/.ATTRIBUTES/VARIABLE_VALUE"
        return torch.from_numpy(reader.get_tensor(key)).to(device)

    return [(tensor(i, "kernel"), tensor(i, "bias")) for i in range(5)]


def predict(x, layers):
    for kernel, bias in layers[:3]:
        x = torch.tanh(x @ kernel + bias)
    bond_kernel, bond_bias = layers[3]
    atom_kernel, atom_bias = layers[4]
    bonds = (x @ bond_kernel + bond_bias).reshape(-1, 5, 9, 9)
    bonds = torch.softmax((bonds + bonds.transpose(2, 3)) / 2, dim=1)
    atoms = torch.softmax((x @ atom_kernel + atom_bias).reshape(-1, 9, 5), dim=2)
    return atoms.cpu().numpy().argmax(axis=2), bonds.cpu().numpy().argmax(axis=1)


@torch.inference_mode()
def generate(latents, batch_size):
    use_fp32()
    layers = load_layers("npu:0")
    atoms, bonds = [], []
    for start in range(0, len(latents), batch_size):
        batch = torch.from_numpy(latents[start : start + batch_size]).to("npu:0")
        atom_ids, bond_ids = predict(batch, layers)
        atoms.append(atom_ids)
        bonds.append(bond_ids)
    return np.concatenate(atoms).astype(np.int8), np.concatenate(bonds).astype(np.int8)


if __name__ == "__main__":
    infer.main(generate)
