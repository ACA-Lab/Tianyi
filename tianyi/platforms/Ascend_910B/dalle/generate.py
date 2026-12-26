"""Sample 256 image tokens per prompt, then decode each grid in FP32."""

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import torch
from huggingface_hub import snapshot_download
from PIL import Image

from tianyi.models.text_to_image import read_requests
from tianyi.models.vqgan_imagenet_f16_16384.torch_vqgan import VQModel, load_weights
from tianyi.platforms.Ascend_910B.device import use_fp32

MODELS = Path(__file__).resolve().parents[3] / "models"


def load_pipeline(config, encoder):
    root = Path(snapshot_download(**config["checkpoint"]))
    model = json.loads((root / "config.json").read_text())
    bart = encoder(root, model)
    decoder = config.get("decoder")
    if decoder is None:
        source = MODELS / "vqgan_imagenet_f16_16384/config.json"
        decoder = json.loads(source.read_text())["model"]
    weights = Path(snapshot_download(**decoder))
    vq = VQModel(json.loads((weights / "config.json").read_text()))
    load_weights(vq, weights / "flax_model.msgpack")
    return bart, model, vq.eval().to("npu:0")


def sampler(variant, scale):
    @jax.jit
    @jax.vmap
    def draw(key, logits, history, position):
        sample, following = jax.random.split(key)
        if variant != "legacy":
            cond, uncond = logits
            logits = uncond + scale * (cond - uncond)
        if variant == "mega":
            logits = logits.at[16385].set(-jnp.inf)  # min_length=257
        if variant == "legacy":
            # Check only completed trigrams, with the same prefix as the last two tokens.
            banned = (
                (history[:-2] == history[position - 2])
                & (history[1:-1] == history[position - 1])
                & (jnp.arange(255) < position - 2)
            )
            ids = jnp.where(banned, history[2:], logits.size)
            logits = logits.at[ids].set(-jnp.inf, mode="drop")
        if variant != "mini":
            values, ids = jax.lax.top_k(logits, 50)
            # FlaxTopKLogitsWarper creates a fresh default FP32 array.
            logits = jnp.full(logits.shape, -jnp.inf).at[ids].set(values)
        return following, jax.random.categorical(sample, logits[None, :])[0]

    return draw


def sample_codes(bart, model, requests, variant, draw):
    b = len(requests)
    keys = jnp.stack([jax.random.PRNGKey(r["seed"]) for r in requests])
    if variant != "legacy":
        keys = jax.vmap(lambda k: jax.random.split(k, 1)[0])(keys)
    seq = np.full((b, 257), model["pad_token_id"], np.int32)
    seq[:, 0] = model["decoder_start_token_id"]
    decode = bart.encode([r["prompt"] for r in requests])
    for i in range(1, 257):
        token = torch.from_numpy(seq[:, i - 1 : i].astype(np.int64)).to("npu:0")
        logits = decode(token, i - 1)
        keys, ids = draw(keys, logits.cpu().numpy(), seq, np.full(b, i, np.int32))
        seq[:, i] = np.asarray(ids)
    return seq[:, 1:]


def decode_image(vq, codes):
    tokens = torch.tensor(codes[None, :], device="npu:0", dtype=torch.long)
    pixels = vq.decode_code(tokens)[0].permute(1, 2, 0).cpu().numpy()
    return Image.fromarray((pixels.clip(0, 1) * 255).astype(np.uint8))


@torch.inference_mode()
def main(name, variant, encoder, description):
    requests, _ = read_requests(description)
    config = json.loads((MODELS / name / "config.json").read_text())
    use_fp32()
    bart, model, vq = load_pipeline(config, encoder)
    draw = sampler(variant, config.get("condition_scale"))
    for start in range(0, len(requests), 20):
        batch = requests[start : start + 20]
        codes = sample_codes(bart, model, batch, variant, draw)
        for request, grid in zip(batch, codes, strict=True):
            output = Path(request["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            decode_image(vq, grid).save(output)
