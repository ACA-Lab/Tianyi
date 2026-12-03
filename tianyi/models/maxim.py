"""Load and run the final stage of a MAXIM TensorFlow SavedModel."""

import numpy as np
import tensorflow as tf
from huggingface_hub import snapshot_download
from PIL import Image


def load_saved_model(snapshot):
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)
    path = snapshot_download(**snapshot)
    return tf.saved_model.load(path).signatures["serving_default"]


def restore_image(model, image):
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
    with tf.device("/GPU:0"):
        stages = model(input_1=tf.convert_to_tensor(rgb[None], dtype=tf.float32))
    pixels = np.clip(stages["tf.__operators__.add_395"].numpy()[0], 0, 1)
    if pixels.shape != rgb.shape or not np.isfinite(pixels).all():
        raise ValueError("Invalid MAXIM final-stage reconstruction")
    return Image.fromarray(np.rint(pixels * 255).astype(np.uint8))
