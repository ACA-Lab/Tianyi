"""Deblur RGB photographs with the three-stage MAXIM GoPro SavedModel."""

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from huggingface_hub import snapshot_download
from PIL import Image


def load_model():
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)
    path = snapshot_download(**config["snapshot"])
    return tf.saved_model.load(path).signatures["serving_default"]


def deblur(model, image):
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
    with tf.device("/GPU:0"):
        stages = model(input_1=tf.convert_to_tensor(rgb[None], dtype=tf.float32))
    pixels = np.clip(stages["tf.__operators__.add_395"].numpy()[0], 0, 1)
    if pixels.shape != rgb.shape or not np.isfinite(pixels).all():
        raise ValueError("Invalid MAXIM final-stage reconstruction")
    return Image.fromarray(np.rint(pixels * 255).astype(np.uint8))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    model = load_model()
    with Image.open(args.image) as image:
        result = deblur(model, image)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.save(args.output)


if __name__ == "__main__":
    main()
