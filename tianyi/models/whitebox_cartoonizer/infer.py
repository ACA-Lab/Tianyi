"""Cartoonize a source image with the White-box Cartoonizer SavedModel."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from tianyi.models.image_to_image import run_cli


def prepare_image(path):
    with Image.open(path) as source:
        bgr = np.asarray(source.convert("RGB"))[:, :, ::-1]
    height, width = bgr.shape[:2]
    if min(height, width) > 720:
        if height > width:
            height, width = int(720 * height / width), 720
        else:
            height, width = 720, int(720 * width / height)
    if min(height, width) < 8:
        raise ValueError("The image must be at least 8 pixels in each dimension")
    resized = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)
    cropped = resized[: height // 8 * 8, : width // 8 * 8]
    return cropped.astype(np.float32)[None] / 127.5 - 1.0


def save_image(result, path):
    pixels = np.clip((result[0] + 1.0) * 127.5, 0, 255).astype(np.uint8)
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB)).save(output)


def load_pipeline(config):
    import tensorflow as tf
    from huggingface_hub import snapshot_download

    path = snapshot_download(**config["snapshot"])
    with tf.device("/GPU:0"):
        return tf.saved_model.load(path)


def edit(model, request, sampling):
    import tensorflow as tf

    inputs = prepare_image(request["image"])
    with tf.device("/GPU:0"):
        result = model.signatures["serving_default"](tf.constant(inputs))[
            "final_output:0"
        ]
    save_image(result.numpy(), request["output"])


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
