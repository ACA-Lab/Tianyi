"""Generate molecular graphs from 64-dimensional latent vectors."""

import argparse
import json
from pathlib import Path

import numpy as np
from huggingface_hub import snapshot_download


def generate(latents, batch_size):
    import tensorflow as tf

    config = json.loads(Path(__file__).with_name("config.json").read_text())
    checkpoint = snapshot_download(
        **config["checkpoint"], allow_patterns=["saved_model.pb", "variables/*"]
    )
    graph = tf.Graph()
    session_config = tf.compat.v1.ConfigProto(allow_soft_placement=True)
    session_config.gpu_options.allow_growth = True
    bonds, atoms = [], []
    with tf.compat.v1.Session(graph=graph, config=session_config) as session:
        metadata = tf.compat.v1.saved_model.loader.load(session, ["serve"], checkpoint)
        signature = metadata.signature_def["serving_default"]
        latent_input = graph.get_tensor_by_name(signature.inputs["input_1"].name)
        adjacency = graph.get_tensor_by_name(signature.outputs["softmax"].name)
        features = graph.get_tensor_by_name(signature.outputs["softmax_1"].name)
        for start in range(0, len(latents), batch_size):
            bond_scores, atom_scores = session.run(
                (adjacency, features),
                feed_dict={latent_input: latents[start : start + batch_size]},
            )
            bonds.append(bond_scores.argmax(axis=1))
            atoms.append(atom_scores.argmax(axis=2))
    return np.concatenate(atoms).astype(np.int8), np.concatenate(bonds).astype(np.int8)


def main(generate_graphs=generate):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latents", type=Path, required=True, help="NumPy .npy file")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    atom_ids, bond_ids = generate_graphs(np.load(args.latents), args.batch_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, atom_ids=atom_ids, bond_ids=bond_ids)


if __name__ == "__main__":
    main()
