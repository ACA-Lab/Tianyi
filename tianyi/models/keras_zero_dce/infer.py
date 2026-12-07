"""Keras Zero-DCE low-light enhancement at the source image resolution."""

from pathlib import Path

import tensorflow as tf
from huggingface_hub import snapshot_download
from PIL import Image

from tianyi.models.image_to_image import run_cli


def load_pipeline(config):
    with tf.device("/GPU:0"):
        return tf.saved_model.load(snapshot_download(**config["snapshot"]))


def enhance(model, pixels):
    with tf.device("/GPU:0"):
        image = tf.convert_to_tensor((pixels / 255.0)[None], dtype=tf.float32)
        curves = model.signatures["serving_default"](input_3=image)["conv2d_20"]
        for curve in tf.split(curves, 8, axis=-1):
            image = image + curve * (tf.square(image) - image)
    return image[0]


def edit(model, request, sampling):
    with Image.open(request["image"]) as source:
        pixels = tf.keras.utils.img_to_array(source.convert("RGB"))
    with tf.device("/GPU:0"):
        enhanced = tf.cast(enhance(model, pixels) * 255, tf.uint8).numpy()
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(enhanced).save(output)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
