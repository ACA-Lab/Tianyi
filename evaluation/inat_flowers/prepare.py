"""Download and center-crop the frozen iNaturalist flower references."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

import tensorflow as tf


def encode_reference(data):
    image = tf.io.decode_image(data, channels=3, expand_animations=False)
    image = tf.cast(image, tf.float32)
    height, width = tf.shape(image)[:2]
    side = tf.minimum(height, width)
    square = tf.image.crop_to_bounding_box(
        image, (height - side) // 2, (width - side) // 2, side, side
    )
    resized = tf.image.resize(square, (64, 64), antialias=True, method="bilinear")
    pixels = tf.cast(tf.round(tf.clip_by_value(resized, 0.0, 255.0)), tf.uint8)
    return tf.io.encode_png(pixels).numpy()


def main():
    output = Path("/outputs/references")
    output.mkdir(exist_ok=True)
    manifest = json.loads(Path(__file__).with_name("references.json").read_text())

    def fetch(row):
        with urlopen(row["url"], timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != row["source_sha256"]:
            raise ValueError(f"iNaturalist source changed: {row['observation']}")
        encoded = encode_reference(data)
        if hashlib.sha256(encoded).hexdigest() != row["processed_sha256"]:
            raise ValueError(f"Reference preprocessing changed: {row['observation']}")
        (output / row["file"]).write_bytes(encoded)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(fetch, manifest))


if __name__ == "__main__":
    main()
