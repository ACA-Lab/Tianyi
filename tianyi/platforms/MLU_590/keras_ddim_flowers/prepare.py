"""Export the SavedModel and sample its TensorFlow Philox noise on the CPU."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf


def prepare(snapshot, output, seed, count):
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
            output / "model.onnx",
        ],
        check=True,
    )
    model = tf.saved_model.load(str(snapshot))
    latents = np.stack(
        [
            tf.random.Generator.from_seed(seed + index)
            .normal((1, 64, 64, 3), dtype=tf.float32)
            .numpy()
            for index in range(count)
        ]
    )
    np.save(output / "noise.npy", latents, allow_pickle=False)
    normalizer = getattr(model, "normalizer", None)
    if hasattr(normalizer, "mean") and hasattr(normalizer, "variance"):
        state = {
            "mean": normalizer.mean.numpy().tolist(),
            "variance": normalizer.variance.numpy().tolist(),
        }
        (output / "normalizer.json").write_text(json.dumps(state))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("count", type=int)
    args = parser.parse_args()
    prepare(args.snapshot, args.output, args.seed, args.count)
