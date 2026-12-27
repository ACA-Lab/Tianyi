"""Sample the Keras flower DDIM with a PyTorch U-Net on Ascend 910B."""

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from PIL import Image

from tianyi.platforms.Ascend_910B.device import use_fp32


class UNet:
    def __init__(self, variables, device):
        self.weights = []
        for variable in variables:
            tensor = torch.from_numpy(variable.numpy())
            if tensor.ndim == 4:
                tensor = tensor.permute(3, 2, 0, 1).contiguous()
            self.weights.append(tensor.to(device))

    def conv(self, x, index):
        weight, bias = self.weights[index : index + 2]
        return F.conv2d(x, weight, bias, padding=weight.size(2) // 2)

    def block(self, x, index):
        mean, variance = self.weights[index : index + 2]
        hidden = F.batch_norm(x, mean, variance, eps=0.001)
        hidden = self.conv(F.silu(self.conv(hidden, index + 2)), index + 4)
        residual = x if x.shape[1] == hidden.shape[1] else self.conv(x, index + 6)
        return residual + hidden

    def __call__(self, x, embedding):
        time = embedding.view(1, 32, 1, 1).expand(1, 32, 64, 64)
        hidden = torch.cat([self.conv(x, 0), time], 1)
        skips = []
        # Offsets follow the serving_default variable order. A skip projection adds two tensors.
        for index in (2, 16, 30):
            hidden = self.block(hidden, index)
            skips.append(hidden)
            hidden = self.block(hidden, index + 8)
            skips.append(hidden)
            hidden = F.avg_pool2d(hidden, 2)
        hidden = self.block(self.block(hidden, 44), 52)
        for index in (58, 74, 90):
            hidden = F.interpolate(
                hidden, scale_factor=2, mode="bilinear", align_corners=False
            )
            hidden = self.block(torch.cat((hidden, skips.pop()), 1), index)
            hidden = self.block(torch.cat((hidden, skips.pop()), 1), index + 8)
        return self.conv(hidden, 106)


def schedule(sampling):
    import tensorflow as tf

    steps = sampling["steps"]
    start = tf.acos(tf.constant(sampling["max_signal_rate"], tf.float32))
    end = tf.acos(tf.constant(sampling["min_signal_rate"], tf.float32))
    frequencies = (
        2 * math.pi * tf.exp(tf.linspace(tf.math.log(1.0), tf.math.log(1000.0), 16))
    )
    rates, embeddings = [], []
    for step in range(steps):
        time = tf.ones((1, 1, 1, 1), tf.float32) - step / steps
        angle = start + time * (end - start)
        next_angle = start + (time - 1.0 / steps) * (end - start)
        noise = tf.sin(angle)
        rates.append(
            tf.stack([noise, tf.cos(angle), tf.sin(next_angle), tf.cos(next_angle)])
        )
        phase = frequencies * noise**2
        embeddings.append(tf.concat([tf.sin(phase), tf.cos(phase)], -1))
    return (
        torch.from_numpy(tf.stack(rates).numpy().reshape(steps, 4)),
        torch.from_numpy(tf.stack(embeddings).numpy().reshape(steps, 32)),
    )


def initial_noise(seed):
    import tensorflow as tf

    generator = tf.random.Generator.from_seed(seed)
    return generator.normal((1, 64, 64, 3), dtype=tf.float32).numpy()


def sample(model, x, rates, embeddings):
    for row, embedding in zip(rates, embeddings):
        noise_rate, signal_rate, next_noise, next_signal = row.unbind()
        noise = model(x, embedding)
        image = (x - noise_rate * noise) / signal_rate
        x = next_signal * image + next_noise * noise
    return image


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
    import tensorflow as tf

    use_fp32()
    config_path = (
        Path(__file__).resolve().parents[3] / "models/keras_ddim_flowers/config.json"
    )
    config = json.loads(config_path.read_text())
    checkpoint = snapshot_download(
        **config["checkpoint"], allow_patterns=["saved_model.pb", "variables/*"]
    )
    saved = tf.saved_model.load(checkpoint)
    model = UNet(saved.signatures["serving_default"].variables, "npu:0")
    rates, embeddings = (tensor.to("npu:0") for tensor in schedule(config["sampling"]))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for index in range(args.count):
        seed = args.seed + index
        x = (
            torch.from_numpy(initial_noise(seed))
            .permute(0, 3, 1, 2)
            .contiguous()
            .to("npu:0")
        )
        image = sample(model, x, rates, embeddings)
        pixels = (image[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(
            np.uint8
        )
        Image.fromarray(pixels).save(
            args.output_dir / f"flower_{index:03d}_seed_{seed}.png"
        )


if __name__ == "__main__":
    main()
