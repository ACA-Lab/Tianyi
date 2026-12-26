"""Cartoonize an image with the White-box SavedModel on MetaX C500."""

from pathlib import Path

import tensorflow as tf

from tianyi.models.image_to_image import run_cli
from tianyi.models.whitebox_cartoonizer import infer as reference


def load_pipeline(config):
    tf.config.set_soft_device_placement(False)
    (gpu,) = tf.config.list_physical_devices("GPU")
    tf.config.experimental.set_memory_growth(gpu, True)
    return reference.load_pipeline(config)


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        reference.edit,
        Path(reference.__file__).with_name("config.json"),
        __doc__,
        prompt_required=False,
    )
