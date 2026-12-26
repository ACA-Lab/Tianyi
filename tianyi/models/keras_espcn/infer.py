"""Upscale grayscale images with the Keras ESPCN SavedModel."""

import argparse
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from huggingface_hub import snapshot_download
from PIL import Image


@contextmanager
def load_model():
    import tensorflow as tf

    config = json.loads(Path(__file__).with_name("config.json").read_text())
    path = snapshot_download(**config["snapshot"])
    tf.compat.v1.disable_eager_execution()
    settings = tf.compat.v1.ConfigProto(allow_soft_placement=True)
    settings.gpu_options.allow_growth = True
    with tf.compat.v1.Session(graph=tf.Graph(), config=settings) as session:
        meta = tf.compat.v1.saved_model.loader.load(session, ["serve"], path)
        signature = meta.signature_def["serving_default"]
        image = session.graph.get_tensor_by_name(signature.inputs["input_1"].name)
        result = session.graph.get_tensor_by_name(
            signature.outputs["tf.nn.depth_to_space"].name
        )
        yield session.make_callable(result, feed_list=[image])


def upscale(predict, image):
    pixels = np.asarray(image.convert("L"), dtype=np.float32) / 255
    return np.clip(predict(pixels[None, :, :, None])[0, :, :, 0], 0, 1)


def to_image(pixels):
    return Image.fromarray(np.rint(pixels * 255).astype(np.uint8))


def main(loader=load_model):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with loader() as predict, Image.open(args.image) as image:
        result = to_image(upscale(predict, image))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.save(args.output)


if __name__ == "__main__":
    main()
