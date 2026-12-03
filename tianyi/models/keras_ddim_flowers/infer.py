"""Generate 64 × 64 flower images with the published Keras DDIM SavedModel."""

import argparse
import json
from pathlib import Path

import tensorflow as tf
from huggingface_hub import snapshot_download


def generate(infer, normalizer, sampling, seed):
    steps = sampling["steps"]
    min_angle = tf.acos(tf.constant(sampling["max_signal_rate"], tf.float32))
    max_angle = tf.acos(tf.constant(sampling["min_signal_rate"], tf.float32))
    generator = tf.random.Generator.from_seed(seed)
    noise_image = generator.normal((1, 64, 64, 3), dtype=tf.float32)

    for step in range(steps):
        times = tf.ones((1, 1, 1, 1), tf.float32) - step / steps
        angle = min_angle + times * (max_angle - min_angle)
        noise_rate, signal_rate = tf.sin(angle), tf.cos(angle)
        outputs = infer(input_1=noise_image, input_2=noise_rate, input_3=signal_rate)
        first, second = (tf.cast(outputs[key], tf.float32) for key in sorted(outputs))

        # Identify the noise output by the SavedModel's reconstruction equation.
        first_error = tf.reduce_mean(
            tf.abs(second - (noise_image - noise_rate * first) / signal_rate)
        )
        second_error = tf.reduce_mean(
            tf.abs(first - (noise_image - noise_rate * second) / signal_rate)
        )
        if first_error <= second_error:
            predicted_noise, predicted_image = first, second
        else:
            predicted_noise, predicted_image = second, first
        next_times = times - 1.0 / steps
        next_angle = min_angle + next_times * (max_angle - min_angle)
        noise_image = (
            tf.cos(next_angle) * predicted_image + tf.sin(next_angle) * predicted_noise
        )

    if hasattr(normalizer, "mean") and hasattr(normalizer, "variance"):
        predicted_image = normalizer.mean + predicted_image * tf.sqrt(
            normalizer.variance
        )
    pixels = tf.cast(tf.clip_by_value(predicted_image, 0.0, 1.0)[0] * 255, tf.uint8)
    return tf.io.encode_png(pixels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    checkpoint = snapshot_download(
        **config["checkpoint"], allow_patterns=["saved_model.pb", "variables/*"]
    )
    model = tf.saved_model.load(checkpoint)
    infer = model.signatures["serving_default"]
    normalizer = getattr(model, "normalizer", None)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for index in range(args.count):
        seed = args.seed + index
        image = generate(infer, normalizer, config["sampling"], seed)
        path = args.output_dir / f"flower_{index:03d}_seed_{seed}.png"
        tf.io.write_file(str(path), image)


if __name__ == "__main__":
    main()
