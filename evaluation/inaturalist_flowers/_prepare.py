"""Download and center-crop the 100 iNaturalist flower photographs."""

import csv
import hashlib
from pathlib import Path
from urllib.request import urlopen

import tensorflow as tf


def prepare(output):
    tf.config.set_visible_devices([], "GPU")
    output.mkdir(parents=True, exist_ok=True)
    with (
        Path(__file__)
        .with_name("references.csv")
        .open(encoding="utf-8", newline="") as stream
    ):
        for row in csv.DictReader(stream):
            target = output / row["name"]
            if (
                target.is_file()
                and hashlib.sha256(target.read_bytes()).hexdigest()
                == row["crop_sha256"]
            ):
                continue
            with urlopen(row["image_url"], timeout=60) as response:
                source = response.read()
            if hashlib.sha256(source).hexdigest() != row["source_sha256"]:
                raise ValueError(f"iNaturalist image changed: {row['observation_url']}")
            image = tf.io.decode_image(source, channels=3, expand_animations=False)
            height, width = tf.shape(image)[:2]
            side = tf.minimum(height, width)
            image = tf.image.crop_to_bounding_box(
                tf.cast(image, tf.float32),
                (height - side) // 2,
                (width - side) // 2,
                side,
                side,
            )
            image = tf.image.resize(image, (64, 64), antialias=True)
            pixels = tf.cast(tf.round(tf.clip_by_value(image, 0, 255)), tf.uint8)
            png = tf.io.encode_png(pixels).numpy()
            if hashlib.sha256(png).hexdigest() != row["crop_sha256"]:
                raise ValueError(f"iNaturalist reference crop differs: {row['name']}")
            target.write_bytes(png)


if __name__ == "__main__":
    prepare(Path("/outputs/reference"))
