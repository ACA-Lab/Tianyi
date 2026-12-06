"""Cartoonize a source image with the White-box Cartoonizer SavedModel."""

from pathlib import Path

import tensorflow as tf
from huggingface_hub import snapshot_download

from tianyi.models.image_to_image import run_cli
from tianyi.models.whitebox_cartoonizer.image import prepare_image, save_image


def load_pipeline(config):
    path = snapshot_download(**config["snapshot"])
    with tf.device("/GPU:0"):
        return tf.saved_model.load(path)


def edit(model, request, sampling):
    inputs = prepare_image(request["image"])
    with tf.device("/GPU:0"):
        result = model.signatures["serving_default"](tf.constant(inputs))[
            "final_output:0"
        ]
    save_image(result.numpy(), request["output"])


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
