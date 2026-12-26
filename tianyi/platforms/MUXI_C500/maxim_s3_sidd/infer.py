"""Denoise images with the MAXIM SIDD SavedModel on MetaX C500."""

from pathlib import Path

import tensorflow as tf

from tianyi.models.image_to_image import run_cli
from tianyi.models.maxim_s3_sidd import infer


def load_model(config):
    tf.config.set_soft_device_placement(False)
    if not tf.config.list_physical_devices("GPU"):
        raise RuntimeError("TensorFlow could not see the allocated MetaX C500")
    return infer.load_model(config)


if __name__ == "__main__":
    run_cli(
        load_model,
        infer.denoise,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
        prompt_required=False,
    )
