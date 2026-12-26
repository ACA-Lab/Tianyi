"""Generate 24 × 24 CryptoGAN sprites from the original TensorFlow weights."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

from tianyi.models.crypto_gan.infer import render
from tianyi.platforms.Ascend_910B.device import use_fp32


def load_weights():
    config = Path(__file__).resolve().parents[3] / "models/crypto_gan/config.json"
    repo = json.loads(config.read_text())
    path = hf_hub_download(
        repo["repo_id"],
        filename="variables/variables.data-00000-of-00001",
        revision=repo["revision"],
    )
    data = Path(path).read_bytes()
    index = json.loads(Path(__file__).with_name("checkpoint_index.json").read_text())
    weights = {}
    for key, record in index.items():
        shape = record["shape"]
        values = np.frombuffer(
            data, dtype="<f4", count=int(np.prod(shape)), offset=record["offset"]
        )
        if hashlib.sha256(values).hexdigest() != record["sha256"]:
            raise ValueError(f"CryptoGAN checkpoint mismatch for {key}")
        tensor = torch.from_numpy(values.copy()).reshape(shape)
        if tensor.ndim == 4:
            tensor = tensor.permute(3, 2, 0, 1).contiguous()
        weights[key] = tensor.to("npu:0")
    return weights


class Generator:
    def __init__(self):
        self.weights = load_weights()

    def weight(self, layer, name="kernel"):
        return self.weights[f"layer_with_weights-{layer}/{name}"]

    def activate(self, x, layer):
        x = F.batch_norm(
            x,
            self.weight(layer, "moving_mean"),
            self.weight(layer, "moving_variance"),
            self.weight(layer, "gamma"),
            self.weight(layer, "beta"),
            eps=0.001,
        )
        return F.leaky_relu(x, 0.2)

    def __call__(self, z):
        x = self.activate(z @ self.weight(0), 1)
        x = x.view(-1, 6, 6, 256).permute(0, 3, 1, 2).contiguous()
        x = self.activate(F.conv_transpose2d(x, self.weight(2), padding=1), 3)
        # TensorFlow SAME padding drops the extra row and column at the end.
        x = F.conv_transpose2d(x, self.weight(4), stride=2)
        x = self.activate(x[:, :, :12, :12].contiguous(), 5)
        x = F.conv_transpose2d(x, self.weight(6), stride=2, padding=1)[:, :, :24, :24]
        return ((torch.tanh(x) + 1) / 2).permute(0, 2, 3, 1)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    use_fp32()
    model = Generator()
    for mode in ("rgba", "rgb"):
        (args.output_dir / mode).mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "samples.jsonl").open("w") as manifest:
        for i in range(args.count):
            seed = args.seed + i
            noise = np.random.RandomState(seed).normal(size=(1, 100)).astype(np.float32)
            prediction = model(torch.from_numpy(noise).to("npu:0"))
            rgba, rgb = render(prediction.cpu().numpy())
            name = f"{i:05d}.png"
            rgba.save(args.output_dir / "rgba" / name)
            rgb.save(args.output_dir / "rgb" / name)
            print(json.dumps({"seed": seed, "file": f"rgb/{name}"}), file=manifest)


if __name__ == "__main__":
    main()
