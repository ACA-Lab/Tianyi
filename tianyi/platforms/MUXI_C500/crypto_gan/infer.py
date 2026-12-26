"""Generate CryptoGAN sprites from the original SavedModel on MetaX C500."""

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from torch import nn

from tianyi.models.crypto_gan import infer


def round_tf32(x):
    # Keep ten mantissa bits, rounding halfway values to the even result.
    bits = x.contiguous().view(torch.int32)
    return ((bits + 4095 + ((bits >> 13) & 1)) & -8192).view(torch.float32)


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.dense = nn.Linear(100, 6 * 6 * 256, bias=False)
        self.bn0 = nn.BatchNorm1d(6 * 6 * 256, eps=1e-3)
        self.deconv1 = nn.ConvTranspose2d(256, 128, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(128, eps=1e-3)
        self.deconv2 = nn.ConvTranspose2d(128, 64, 3, stride=2, bias=False)
        self.bn2 = nn.BatchNorm2d(64, eps=1e-3)
        self.deconv3 = nn.ConvTranspose2d(64, 4, 5, stride=2, bias=False)

    def forward(self, z):
        x = F.leaky_relu(self.bn0(self.dense(z)), 0.2)
        x = x.reshape(-1, 6, 6, 256).permute(0, 3, 1, 2).contiguous()
        # Only the first transposed convolution uses TF32 inputs.
        x = self.deconv1(round_tf32(x))
        x = F.leaky_relu(self.bn1(x), 0.2)
        # Match TensorFlow SAME padding for the two stride-2 layers.
        x = self.deconv2(x)[:, :, :12, :12]
        x = F.leaky_relu(self.bn2(x), 0.2)
        x = self.deconv3(x)[:, :, 1:25, 1:25]
        return (torch.tanh(x) + 1) / 2


@torch.no_grad()
def load_generator(source):
    checkpoint = tf.train.load_checkpoint(str(source / "variables/variables"))

    def tensor(layer, name):
        key = f"layer_with_weights-{layer}/{name}/.ATTRIBUTES/VARIABLE_VALUE"
        return torch.from_numpy(checkpoint.get_tensor(key))

    model = Generator()
    model.dense.weight.copy_(tensor(0, "kernel").T)
    for index, layer in enumerate((model.bn0, model.bn1, model.bn2)):
        key = 2 * index + 1
        layer.weight.copy_(tensor(key, "gamma"))
        layer.bias.copy_(tensor(key, "beta"))
        layer.running_mean.copy_(tensor(key, "moving_mean"))
        layer.running_var.copy_(tensor(key, "moving_variance"))
    for index, layer in enumerate((model.deconv1, model.deconv2, model.deconv3), 1):
        kernel = tensor(2 * index, "kernel").permute(3, 2, 0, 1)
        layer.weight.copy_(kernel)
    model.deconv1.weight.copy_(round_tf32(model.deconv1.weight))
    return model.eval()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    config = json.loads(Path(infer.__file__).with_name("config.json").read_text())
    source = snapshot_download(
        config["repo_id"],
        revision=config["revision"],
        allow_patterns=["saved_model.pb", "keras_metadata.pb", "variables/*"],
    )
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = load_generator(Path(source)).to("cuda")
    for folder in ("rgba", "rgb"):
        (args.output_dir / folder).mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "samples.jsonl").open("w") as manifest:
        for index in range(args.count):
            seed = args.seed + index
            noise = np.random.RandomState(seed).normal(size=(1, 100)).astype(np.float32)
            prediction = model(torch.from_numpy(noise).to("cuda"))
            rgba, rgb = infer.render(prediction.permute(0, 2, 3, 1).cpu().numpy())
            name = f"{index:05d}.png"
            rgba.save(args.output_dir / "rgba" / name)
            rgb.save(args.output_dir / "rgb" / name)
            manifest.write(json.dumps({"seed": seed, "file": f"rgb/{name}"}) + "\n")


if __name__ == "__main__":
    main()
