"""Generate AiM tokens with a recurrent Mamba2 state on Ascend 910B."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from PIL import Image
from safetensors.torch import load_file
from torch.nn import functional as F
from vq_model import VQ_models

from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import philox_words


def sample(logits, seeds, step):
    scores = logits.cpu()
    scores = scores.masked_fill(scores < scores.topk(600).values[:, -1:], -torch.inf)
    ordered, indices = scores.sort()
    discard = ordered.softmax(-1).cumsum(-1) <= 0.02
    scores.masked_fill_(discard.scatter(-1, indices, discard), -torch.inf)
    probabilities = scores.softmax(-1)

    # CUDA multinomial draws an exponential for each original vocabulary column.
    # The label draw consumed counter zero.
    rows, cols = torch.where(probabilities > 0)
    raw = philox_words(seeds[rows.numpy()], cols.numpy(), step + 1)[0]
    uniform = (raw.astype(np.float32) + 0.5) * np.float32(2**-32)
    exponentials = np.where(
        uniform >= 1, np.finfo(np.float32).eps / 2, -np.log(uniform)
    )
    probabilities[rows, cols] /= torch.from_numpy(exponentials)
    return probabilities.argmax(-1)


def rms(x, weight):
    return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + 1e-5) * weight


def affine(x, weights, prefix):
    return F.linear(x, weights[prefix + ".weight"], weights[prefix + ".bias"])


class Block:
    """Keep four convolution inputs and the selective state across token steps."""

    def __init__(self, weights, condition, group):
        batch, hidden = condition.shape
        self.width = 2 * hidden
        self.heads = hidden // 32
        self.weights = weights
        if group is None:
            self.modulation = affine(condition, weights, "adaLN_modulation.1").chunk(
                3, 1
            )
        else:
            self.modulation = (group + weights["scale_shift_table"]).unbind(1)
        self.conv = condition.new_zeros(batch, self.width + 256, 4)
        self.state = condition.new_zeros(batch, self.heads, 64, 128)
        self.a = -weights["mixer.A_log"].exp()
        self.kernel = weights["mixer.conv1d.weight"].squeeze(1)

    def __call__(self, x):
        weights = self.weights
        shift, scale, gate = self.modulation
        normalized = rms(x, weights["norm.weight"]) * (1 + scale) + shift
        z, v, dt = F.linear(normalized, weights["mixer.in_proj.weight"]).split(
            [self.width, self.width + 256, self.heads], -1
        )
        self.conv = torch.cat((self.conv[:, :, 1:], v.unsqueeze(-1)), -1)
        activated = F.silu(
            (self.conv * self.kernel).sum(-1) + weights["mixer.conv1d.bias"]
        )
        u, b, c = activated.split([self.width, 128, 128], -1)
        dt = F.softplus(dt + weights["mixer.dt_bias"])
        u = u.reshape(-1, self.heads, 64)
        decay = (self.a * dt).exp()
        db = dt[:, :, None] * b[:, None, :]
        self.state = (
            self.state * decay[:, :, None, None] + u[:, :, :, None] * db[:, :, None, :]
        )
        y = (self.state * c[:, None, None, :]).sum(-1) + weights["mixer.D"][:, None] * u
        y = rms(y.flatten(1) * F.silu(z), weights["mixer.norm.weight"])
        return x + gate * F.linear(y, weights["mixer.out_proj.weight"])


def predict(weights, config, seeds, labels):
    # Class and null conditions share the same token history.
    classes = torch.tensor(labels + [1000] * len(labels), device="npu:0")
    hidden = F.embedding(classes, weights["cls_embed.embedding_table.weight"])
    condition = F.silu(hidden)
    groups = None
    if config["adaln_group"]:
        groups = affine(condition, weights, "adaln_group.1").reshape(
            len(classes), config["num_groups"], 3, -1
        )
    layers = []
    for i in range(config["n_layer"]):
        prefix = f"layers.{i}."
        layer = {
            k.removeprefix(prefix): v
            for k, v in weights.items()
            if k.startswith(prefix)
        }
        group = None if groups is None else groups[:, i % config["num_groups"]]
        layers.append(Block(layer, condition, group))
    shift, scale = affine(condition, weights, "final_layer.adaLN_modulation.1").chunk(
        2, -1
    )
    table = weights["embeddings.word_embeddings.weight"]
    tokens = []
    for pos in range(256):
        if pos:
            embedding = (
                F.embedding(tokens[-1].to("npu:0"), table)
                + weights["embeddings.position_embeddings.weight"][pos]
            )
            hidden = torch.cat((embedding, embedding))
        for layer in layers:
            hidden = layer(hidden)
        hidden = rms(hidden, weights["norm_f.weight"])
        hidden = (
            rms(hidden, weights["final_layer.norm_final.weight"]) * (1 + scale) + shift
        )
        conditional, null = F.linear(hidden, table).chunk(2)
        tokens.append(sample(null + 5 * (conditional - null), seeds, pos))
    return torch.stack(tokens, 1)


@torch.inference_mode()
def main(name):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    use_fp32()
    torch.set_num_threads(2)
    config = Path(__file__).resolve().parents[2] / "models" / name / "config.json"
    checkpoint = json.loads(config.read_text())["checkpoint"]
    root = Path(
        snapshot_download(
            **checkpoint, allow_patterns=["config.json", "model.safetensors"]
        )
    )
    architecture = json.loads((root / "config.json").read_text())
    state = load_file(root / "model.safetensors", device="cpu")
    weights = {
        k.removeprefix("mamba.backbone."): v.to("npu:0")
        for k, v in state.items()
        if k.startswith("mamba.backbone.")
    }
    seeds = np.arange(args.count, dtype=np.uint64) + np.uint64(args.seed)
    labels = (philox_words(seeds, np.zeros_like(seeds), 0)[0] % 1000).tolist()
    tokens = predict(weights, architecture, seeds, labels)
    del weights
    decoder = VQ_models["VQ-f16"]().eval()
    decoder.load_state_dict(
        {
            k.removeprefix("vqvae."): v
            for k, v in state.items()
            if k.startswith("vqvae.")
        },
        strict=True,
    )
    decoder.to("npu:0")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "samples.jsonl").open("w") as records:
        for i, label in enumerate(labels):
            decoded = decoder.decode_code(
                tokens[i : i + 1].to("npu:0"), shape=(1, 8, 16, 16)
            )
            rgb = decoded[0].permute(1, 2, 0).float().cpu().numpy()
            if rgb.min() < 0:
                rgb = (rgb + 1) / 2
            filename = f"{i:03d}.png"
            Image.fromarray(np.round(np.clip(rgb, 0, 1) * 255).astype(np.uint8)).save(
                args.output_dir / filename
            )
            records.write(
                json.dumps({"seed": args.seed + i, "class_id": label, "file": filename})
                + "\n"
            )
