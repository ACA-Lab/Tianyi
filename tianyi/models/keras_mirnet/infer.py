"""Keras MIRNet low-light enhancement at the source image resolution."""

from pathlib import Path

import numpy as np
import tensorflow as tf
from huggingface_hub import snapshot_download
from PIL import Image

from tianyi.models.image_to_image import run_cli


def load_pipeline(config):
    path = snapshot_download(**config["snapshot"])
    tf.compat.v1.disable_eager_execution()
    settings = tf.compat.v1.ConfigProto()
    settings.gpu_options.allow_growth = True
    session = tf.compat.v1.Session(config=settings)
    meta = tf.compat.v1.saved_model.loader.load(session, ["serve"], path)
    signature = meta.signature_def["serving_default"]
    input_tensor = session.graph.get_tensor_by_name(signature.inputs["input_1"].name)
    output_tensor = session.graph.get_tensor_by_name(signature.outputs["add_171"].name)
    return session, input_tensor, output_tensor


def enhance(model, pixels):
    session, input_tensor, output_tensor = model
    return session.run(output_tensor, feed_dict={input_tensor: (pixels / 255.0)[None]})[
        0
    ]


def edit(model, request, sampling):
    with Image.open(request["image"]) as source:
        pixels = np.asarray(source.convert("RGB"), dtype=np.float32)
    enhanced = np.clip(enhance(model, pixels) * 255, 0, 255).astype(np.uint8)
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(enhanced).save(output)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
