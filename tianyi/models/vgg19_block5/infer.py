"""Extract normalized block5_pool embeddings with the VGG19 SavedModel."""

import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from huggingface_hub import snapshot_download

from tianyi.models.image_features import run_cli


def encode(paths):
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    directory = snapshot_download(**config["weights"])
    model = tf.saved_model.load(directory)
    predict = model.signatures["serving_default"]
    features = []
    with tf.device("/GPU:0"):
        for path in paths:
            image = tf.image.decode_image(
                tf.io.read_file(str(path)), channels=3, expand_animations=False
            )
            image = tf.image.resize(image, [128, 128])
            inputs = tf.keras.applications.vgg19.preprocess_input(image[None])
            features.append(predict(input_1=inputs)["block5_pool"].numpy().reshape(-1))
    features = np.stack(features)
    return features / np.linalg.norm(features, axis=1, keepdims=True)


if __name__ == "__main__":
    run_cli(encode, __doc__)
