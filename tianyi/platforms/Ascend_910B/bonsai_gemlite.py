"""Expand the packed Bonsai Image weights for FP16 matrix products on Ascend."""

import json
from pathlib import Path

import torch
from accelerate import init_empty_weights
from diffusers import AutoencoderKLFlux2, Flux2Transformer2DModel
from diffusion_klein import diffusion_forward
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer, Qwen3Config, Qwen3Model

from tianyi.models.video_diffusion import read_requests
from tianyi.platforms.Ascend_910B.device import use_fp32


def hqq_weights(path):
    layers = torch.load(
        path / "qmodel.pt", map_location="cpu", weights_only=True, mmap=True
    )
    state = {}
    for name, layer in layers.items():
        if name == "lm_head":
            continue
        key = name.removeprefix("model.") + ".weight"
        if "weight" in layer:
            state[key] = layer["weight"].half()
            continue

        # HQQ stores the first half of the groups in the high nibbles.
        packed = layer["W_q"]
        codes = torch.cat((packed >> 4, packed & 15))
        scale = layer["scale"].float()
        bias = (-layer["zero"].float() * scale).half().float()
        weights = torch.addcmul(bias, scale, codes.float())
        state[key] = weights.half().view(layer["shape"])
    return state


def unpack_gemlite(packed, scales, zeros, bits, shape):
    # GemLite packs the input axis low bits first. Limit the FP32 scratch space.
    rows, cols = shape
    weights = torch.empty((rows, cols), dtype=torch.float16)
    shifts = torch.arange(0, 8, bits, dtype=torch.uint8)
    group_size = cols // scales.size(0)
    for start in range(0, rows, 512):
        block = slice(start, start + 512)
        data = packed[:, block].T.contiguous().unsqueeze(-1)
        codes = (data >> shifts) & ((1 << bits) - 1)
        scale = scales[:, block].T.unsqueeze(-1)
        bias = zeros[:, block].T.unsqueeze(-1)
        values = codes.view(-1, scales.size(0), group_size).float()
        weights[block] = torch.addcmul(bias, scale, values).flatten(1)
    return weights


def transformer_weights(path):
    config = json.loads((path / "quantization_config.json").read_text())
    state = torch.load(
        path / "state_dict.pt", map_location="cpu", weights_only=True, mmap=True
    )
    for name in config["quantized_fqns"]:
        state.pop(name + ".metadata")
        state[name + ".weight"] = unpack_gemlite(
            state.pop(name + ".W_q"),
            state.pop(name + ".scales"),
            state.pop(name + ".zeros"),
            config["bits"],
            state.pop(name + ".orig_shape").tolist(),
        )
    return {name: weight.half() for name, weight in state.items()}


def load_models(config, device):
    root = Path(snapshot_download(**config["checkpoint"]))
    text = root / "text_encoder-hqq-4bit"
    transformer = root / config["transformer"]
    tokenizer = AutoTokenizer.from_pretrained(text / "tokenizer")
    with init_empty_weights():
        encoder = Qwen3Model(Qwen3Config.from_pretrained(text))
        model = Flux2Transformer2DModel.from_config(
            json.loads((transformer / "config.json").read_text())
        )
    encoder.load_state_dict(hqq_weights(text), assign=True)
    encoder.eval().to(device)
    model.load_state_dict(transformer_weights(transformer), assign=True)
    model.eval().to(device)
    model._inference_dtype = model.dtype
    vae = AutoencoderKLFlux2.from_pretrained(root / "vae", torch_dtype=torch.bfloat16)
    return model, encoder, tokenizer, vae.eval().to(device)


@torch.no_grad()
def main(name, description):
    requests = read_requests(description)
    use_fp32()
    path = Path(__file__).resolve().parents[2] / "models" / name / "config.json"
    config = json.loads(path.read_text())
    models = load_models(config, "npu:0")
    sampling = config["sampling"]
    for request in requests:
        image = diffusion_forward(
            *models,
            request["prompt"],
            seed=request["seed"],
            height=sampling["height"],
            width=sampling["width"],
            num_steps=sampling["steps"],
            guidance=sampling["guidance"],
        )
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        image.save(output)
