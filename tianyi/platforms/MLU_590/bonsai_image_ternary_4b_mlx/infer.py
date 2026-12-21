"""Generate images from PrismML's 2-bit Bonsai Image MLX checkpoint."""

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from PIL import Image
from safetensors.torch import load_file
from transformers import Qwen2TokenizerFast

from tianyi.models.video_diffusion import read_requests
from tianyi.platforms.MLU_590.precision import set_precision

from .packed import qmm
from .transformer import Transformer, attention
from .vae import decode

CONFIG = (
    Path(__file__).resolve().parents[3]
    / "models/bonsai_image_ternary_4b_mlx/config.json"
)


def weights(path, device):
    raw = load_file(str(path), device="cpu")
    raw.pop("bn.num_batches_tracked", None)
    # MLU integer shifts read the original packed bits through a signed view.
    return {
        k: (v.view(torch.int32) if v.dtype == torch.uint32 else v.bfloat16()).to(device)
        for k, v in raw.items()
    }


def tokens(tok, prompt):
    formatted = tok.apply_chat_template(
        [dict(role="user", content=prompt)],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return tok(
        [formatted],
        padding="max_length",
        max_length=512,
        truncation=True,
        add_special_tokens=True,
        return_tensors="np",
    )


def rms(x, w):
    z = x.float()
    return (w.float() * (z * torch.rsqrt(z.square().mean(-1, keepdim=True) + 1e-6))).to(
        x.dtype
    )


def encode_prompt(w, tok, prompt):
    batch = tokens(tok, prompt)
    dev = w["model.embed_tokens.weight"].device
    ids = torch.as_tensor(batch.input_ids[0], device=dev, dtype=torch.long)
    valid = torch.as_tensor(batch.attention_mask, device=dev)
    get = w.__getitem__

    def triple(name):
        return [get(name + "." + s) for s in ("weight", "scales", "biases")]

    words, scale, bias = [x.index_select(0, ids) for x in triple("model.embed_tokens")]
    lanes = torch.arange(8, dtype=torch.int32, device=dev) * 4
    values = ((words[..., None] >> lanes) & 15).reshape(512, 40, 64)
    x = (values.to(torch.bfloat16) * scale[..., None] + bias[..., None]).reshape(
        1, 512, 2560
    )
    seq = torch.arange(512, device=dev, dtype=torch.int32)
    mask = torch.zeros((512, 512), device=dev, dtype=torch.bfloat16).masked_fill(
        (seq[None, :] > seq[:, None]) | (valid == 0), -math.inf
    )[None, None]
    inv = 1.0 / (
        torch.tensor(1000000.0, device=dev, dtype=torch.float32)
        ** (torch.arange(0, 128, 2, device=dev, dtype=torch.float32) / 128)
    )
    phase = (seq.float()[:, None] * inv).repeat(1, 2)
    cos, sin = phase.cos().to(torch.bfloat16), phase.sin().to(torch.bfloat16)
    selected = []
    for i in range(36):
        p = f"model.layers.{i}."

        def linear(z, name):
            return qmm(z, *triple(p + name), bits=4, group_size=64)

        h = rms(x, get(p + "input_layernorm.weight"))

        def head(name, n):
            z = linear(h, "self_attn." + name + "_proj").reshape(1, 512, n, 128)
            if name == "v":
                return z.transpose(1, 2)
            z = rms(z, get(p + "self_attn." + name + "_norm.weight")).transpose(1, 2)
            return z * cos + torch.cat((-z[..., 64:], z[..., :64]), -1) * sin

        q = head("q", 32)
        k = head("k", 8).repeat_interleave(4, 1)
        v = head("v", 8).repeat_interleave(4, 1)
        attn = attention(q.float(), k.float(), v.float(), scale=128**-0.5, mask=mask)
        x = x + linear(
            attn.to(torch.bfloat16).transpose(1, 2).reshape(1, 512, 4096),
            "self_attn.o_proj",
        )
        h = rms(x, get(p + "post_attention_layernorm.weight"))
        x = x + linear(
            F.silu(linear(h, "mlp.gate_proj")) * linear(h, "mlp.up_proj"),
            "mlp.down_proj",
        )
        if i + 1 in (9, 18, 27):
            selected.append(x)
    return torch.cat(selected, -1)


def schedule(device, steps):
    m200 = 0.00016927 * 4096 + 0.45666666
    m10 = 8.73809524e-05 * 4096 + 1.89833333
    a = (m200 - m10) / 190.0
    mu = a * steps + (m200 - 200.0 * a)
    z = torch.linspace(1.0, 1.0 / steps, steps, dtype=torch.float32, device=device)
    e = torch.tensor(mu, dtype=torch.float32, device=device).exp()
    sigma = e / (e + (1.0 / z - 1.0) ** 1.0)
    return sigma * 1000, torch.cat([sigma, z.new_zeros(1)])


def noise(seed, dev):
    # Threefry2x32-20. MLX key packs the high and low halves of the user seed.
    bits = 0xFFFFFFFF
    key = [seed >> 32, seed & bits, 0x1BD11BDA ^ (seed >> 32) ^ (seed & bits)]
    lo = torch.arange(128 * 64 * 64 // 2, device=dev, dtype=torch.int32)
    hi = lo + lo.numel() + key[1]
    lo = lo + key[0]
    for r in range(20):
        shift = (13, 15, 26, 6, 17, 29, 16, 24)[r % 8]
        lo = lo + hi
        hi = ((hi << shift) | ((hi >> (32 - shift)) & ((1 << shift) - 1))) ^ lo
        if r % 4 == 3:
            s = (r + 1) // 4
            lo = lo + key[s % 3]
            hi = hi + key[(s + 1) % 3] + s
    u = torch.cat([lo, hi])
    u = (u.float() + (u < 0).float() * 4294967296.0) / 4294967295.0
    u = (u * 2.0 - 0.9999999403953552).clamp(max=0.9999999403953552)
    z = (math.sqrt(2.0) * torch.erfinv(u)).to(torch.bfloat16)
    return z.reshape(1, 128, 64 * 64).transpose(1, 2)


def position(dev):
    grid = torch.arange(4096, device=dev, dtype=torch.int32)
    seq = torch.arange(512, device=dev, dtype=torch.int32)
    z = seq * 0
    ids = torch.cat(
        [
            torch.stack((z, z, z, seq), 1),
            torch.stack((grid * 0, grid // 64, grid % 64, grid * 0), 1),
        ]
    )
    omega = 1.0 / (
        torch.tensor(2000.0, device=dev, dtype=torch.float32)
        ** (torch.arange(0, 32, 2, device=dev, dtype=torch.float32) / 32)
    )
    freq = (ids.float()[..., None] * omega).reshape(4608, 64)
    return freq.cos(), freq.sin()


@torch.inference_mode()
def main():
    requests = read_requests(__doc__)
    config = json.loads(CONFIG.read_text())
    root = Path(snapshot_download(**config["checkpoint"]))
    device = torch.device("mlu:0")
    torch.mlu.set_device(device)
    set_precision(convolution_tf32=False)
    tokenizer = Qwen2TokenizerFast.from_pretrained(
        str(root / "tokenizer"), local_files_only=True
    )
    encoder = weights(root / "text_encoder-mlx-4bit/model.safetensors", device)
    model = Transformer(
        weights(
            root / "transformer-packed-mflux/diffusion_pytorch_model.safetensors",
            device,
        )
    )
    vae = weights(root / "vae/diffusion_pytorch_model.safetensors", device)
    timesteps, sigmas = schedule(device, config["sampling"]["num_inference_steps"])
    rope = position(device)
    for request in requests:
        context = encode_prompt(encoder, tokenizer, request["prompt"])
        latent = noise(request["seed"], device)
        for i, step in enumerate(timesteps):
            prediction = model(latent, context, step, rope)
            delta = (sigmas[i + 1] - sigmas[i]).to(latent.dtype)
            latent = latent + delta * prediction
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(decode(vae, latent)).save(output)


if __name__ == "__main__":
    main()
