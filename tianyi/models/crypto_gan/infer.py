"""Generate unconditional 24×24 sprites from the CryptoGAN SavedModel."""

import argparse
import json
from pathlib import Path

import numpy as np
from huggingface_hub import snapshot_download
from PIL import Image


def render(prediction):
    if prediction.shape != (1, 24, 24, 4) or not np.isfinite(prediction).all():
        raise ValueError("CryptoGAN returned an invalid sprite")
    pixels = (prediction + 1) / 2 if prediction.min() < -0.25 else prediction
    rgba = (np.clip(pixels[0], 0, 1) * 255).astype(np.uint8)
    alpha = rgba[:, :, 3:4].astype(np.float32) / 255.0
    rgb = (rgba[:, :, :3].astype(np.float32) * alpha + 255 * (1 - alpha)).astype(
        np.uint8
    )
    return Image.fromarray(rgba), Image.fromarray(rgb)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")

    import tensorflow as tf

    config = json.loads(Path(__file__).with_name("config.json").read_text())
    source = snapshot_download(
        config["repo_id"],
        revision=config["revision"],
        allow_patterns=["saved_model.pb", "keras_metadata.pb", "variables/*"],
    )
    rgb_dir = args.output_dir / "rgb"
    rgba_dir = args.output_dir / "rgba"
    for directory in (rgb_dir, rgba_dir):
        directory.mkdir(parents=True, exist_ok=True)

    tf.compat.v1.disable_eager_execution()
    graph = tf.Graph()
    options = tf.compat.v1.ConfigProto(allow_soft_placement=True)
    options.gpu_options.allow_growth = True
    with (
        tf.compat.v1.Session(graph=graph, config=options) as session,
        (args.output_dir / "samples.jsonl").open("w") as manifest,
    ):
        signature = tf.compat.v1.saved_model.loader.load(
            session, ["serve"], source
        ).signature_def["serving_default"]
        latent = graph.get_tensor_by_name(signature.inputs["inputs"].name)
        output = graph.get_tensor_by_name(signature.outputs["postprocess"].name)
        for index in range(args.count):
            seed = args.seed + index
            noise = np.random.RandomState(seed).normal(size=(1, 100)).astype(np.float32)
            rgba, rgb = render(session.run(output, feed_dict={latent: noise}))
            name = f"{index:05d}.png"
            rgba.save(rgba_dir / name)
            rgb.save(rgb_dir / name)
            manifest.write(json.dumps({"seed": seed, "file": f"rgb/{name}"}) + "\n")


if __name__ == "__main__":
    main()
