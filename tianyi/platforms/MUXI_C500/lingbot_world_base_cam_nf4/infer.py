"""Animate an image with the LingBot World NF4 experts on MetaX C500."""

import json
import os
from pathlib import Path

import bitsandbytes.functional as bnb
import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image

from tianyi.models.lingbot_world_base_cam_nf4 import infer
from tianyi.models.video_diffusion import read_requests
from tianyi.platforms.MUXI_C500.pyramid_flow_sd3.noise import normal


def project_time(vector, weights):
    # Align eight BF16 products and the partial sum to a shared exponent.
    total = np.zeros(weights.shape[0], dtype=np.float32)
    for start in range(0, len(vector), 8):
        block = slice(start, start + 8)
        products = weights[:, block] * vector[block]
        largest = np.maximum(np.abs(total), np.abs(products).max(axis=1))
        exponent = np.maximum(np.frexp(largest)[1] - 1, -47)
        unit = np.ldexp(np.float32(1), exponent - 24)
        aligned = (products / unit[:, None]).astype(np.int32)
        value = (total / unit).astype(np.int32) + aligned.sum(axis=1, dtype=np.int32)
        # Drop low bits before the next group, rounding toward zero.
        shift = np.maximum(np.frexp(np.abs(value).astype(np.float64))[1] - 24, 0)
        magnitude = (np.abs(value) >> shift) << shift
        total = (np.sign(value) * magnitude).astype(np.float32) * unit
    return total


def dequantize_nf4(packed, quant_state):
    # Decode the nested scale table before unpacking the two NF4 codes per byte.
    state = quant_state
    nested = state.state2
    blocks = nested.absmax.repeat_interleave(nested.blocksize)[: state.absmax.numel()]
    scales = nested.code[state.absmax.long()] * blocks + float(state.offset)
    codes = torch.stack((packed >> 4, packed & 15), dim=-1).reshape(-1, state.blocksize)
    values = state.code[codes.long()] * scales[:, None]
    weights = values.bfloat16().reshape(state.shape)
    return weights.T if packed.shape[0] == 1 else weights


def time_embedding(layer, inputs, output):
    # Each token receives the same timestep in the image-only workflow.
    vector = inputs[0][0, 0].bfloat16().cpu().float().numpy()
    weights = dequantize_nf4(layer.weight.data, layer.weight.quant_state)
    if weights.shape[0] != layer.out_features:
        weights = weights.T
    projected = project_time(vector, weights.cpu().float().numpy())
    bias = layer.bias.bfloat16().cpu().float()
    row = (torch.from_numpy(projected) + bias).bfloat16().to(output)
    return row.expand_as(output).contiguous()


randn = torch.randn


def initial_noise(*shape, **kwargs):
    generator = kwargs.get("generator")
    if len(shape) != 4 or shape[:2] != (16, 21) or generator is None:
        return randn(*shape, **kwargs)
    # The scheduler consumes the same generator after the initial latent draw.
    offset = generator.get_offset()
    latent = randn(*shape, **kwargs)
    values = normal(generator.initial_seed(), latent.numel(), start_offset=offset)
    return latent.copy_(torch.from_numpy(values).view_as(latent))


def main():
    requests = read_requests(__doc__, image_conditioned=True)
    config = json.loads(Path(infer.__file__).with_name("config.json").read_text())
    os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    bnb.dequantize_4bit = dequantize_nf4
    pipeline = infer.load_pipeline(config["checkpoint"])
    for expert in (pipeline.high_noise_model, pipeline.low_noise_model):
        expert.time_embedding[0].register_forward_hook(time_embedding)

    torch.randn = initial_noise
    for request in requests:
        with Image.open(request["image"]) as source:
            image = source.convert("RGB")
        with torch.inference_mode():
            video = pipeline.generate(
                input_prompt=request["prompt"],
                img=image,
                seed=request["seed"],
                **config["sampling"],
            )
        pixels = ((video + 1) / 2 * 255).clamp(0, 255).byte()
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        frames = pixels.permute(1, 2, 3, 0).cpu().numpy()
        imageio.mimwrite(str(output), frames, fps=config["fps"], codec="libx264")


if __name__ == "__main__":
    main()
