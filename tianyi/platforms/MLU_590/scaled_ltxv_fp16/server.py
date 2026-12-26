"""Run the LTXV 0.9.5 ComfyUI graph with A100 attention and embedding arithmetic."""

import hashlib

import torch
import torch.nn.functional as F

from tianyi.platforms.MLU_590.a100_noise import cache_directory
from tianyi.platforms.MLU_590.comfy_z_image_server import run
from tianyi.platforms.MLU_590.timestep_embedding import FREQUENCY_SHA256


def frequencies(name, digest):
    data = (cache_directory() / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Rebuild {name} with scripts.build_mlu590_sincos")
    return torch.frombuffer(bytearray(data), dtype=torch.float32)


def install_embeddings(model, *, inner_dim=2048):
    time = frequencies("freq256.f32", FREQUENCY_SHA256[256])
    digests = {
        2048: "2f8a34c810b856448466cf8760fccab12ce52ac9acd81a042ab02ef8137673e9",
        4096: "1a774836324c20131276748c647fd4bb9f0be5303e1e7d9f29b8b23ef678a3c4",
    }
    grid = frequencies(f"ltxv{inner_dim}.f32", digests[inner_dim])
    original_time = model.get_timestep_embedding
    original_grid = model.generate_freq_grid_pytorch

    def embedding(
        timesteps,
        embedding_dim,
        flip_sin_to_cos=False,
        downscale_freq_shift=1,
        scale=1,
        max_period=10000,
    ):
        if (embedding_dim, downscale_freq_shift, max_period) != (256, 0, 10000):
            return original_time(
                timesteps,
                embedding_dim,
                flip_sin_to_cos,
                downscale_freq_shift,
                scale,
                max_period,
            )
        angles = timesteps.float().cpu()[:, None] * time * scale
        pair = (angles.sin(), angles.cos())
        return torch.cat(pair[::-1] if flip_sin_to_cos else pair, dim=-1).to(
            timesteps.device
        )

    def rotary_grid(theta, axes, width, device):
        if (theta, axes, width) == (10000, 3, inner_dim):
            return grid.to(device)
        return original_grid(theta, axes, width, device)

    model.get_timestep_embedding = embedding
    model.generate_freq_grid_pytorch = rotary_grid


def tiled_attention(query, key, value, mask, tile=128):
    # A100 visits the last key tile first and rounds probabilities before PV.
    q, k, v = (x.flatten(0, 1).float() for x in (query, key, value))
    maximum = total = result = None
    for start in reversed(range(0, k.shape[1], tile)):
        scores = torch.bmm(q, k[:, start : start + tile].transpose(1, 2)) * (
            query.size(-1) ** -0.5
        )
        if mask is not None:
            scores.view(*query.shape[:3], 128).add_(mask.float())
        peak = scores.amax(-1, keepdim=True)
        if maximum is not None:
            peak = torch.maximum(maximum, peak)
            factor = (maximum - peak).exp_()
            result.mul_(factor)
            total.mul_(factor)
        weights = scores.sub_(peak).exp_()
        mass = weights.sum(-1, keepdim=True)
        block = torch.bmm(weights.bfloat16().float(), v[:, start : start + tile])
        if maximum is None:
            result, total = block, mass
        else:
            result.add_(block)
            total.add_(mass)
        maximum = peak
    return result.div_(total).bfloat16().view_as(query)


def install_attention(*, shape=(32, 4992, 64), tile=128):
    original = F.scaled_dot_product_attention

    def attention(q, k, v, *args, **kwargs):
        mask = kwargs.get("attn_mask")
        if (
            q.device.type == "mlu"
            and q.dtype == torch.bfloat16
            and q.shape[1:] == shape
            and k.shape == v.shape
            and not args
            and kwargs.keys() <= {"attn_mask", "dropout_p", "is_causal"}
            and not kwargs.get("dropout_p")
            and not kwargs.get("is_causal")
        ):
            if k.shape == q.shape and mask is None:
                return tiled_attention(q, k, v, None, tile)
            if k.size(2) == 128 and mask is not None:
                return tiled_attention(q, k, v, mask)
        return original(q, k, v, *args, **kwargs)

    F.scaled_dot_product_attention = attention


def install_rms_norm():
    original = F.rms_norm

    def rms_norm(input, normalized_shape, weight=None, eps=None):
        if input.device.type != "mlu" or input.dtype not in (
            torch.float16,
            torch.bfloat16,
        ):
            return original(input, normalized_shape, weight, eps)
        # PyTorch 2.6 rounds epsilon and the normalized values to the input dtype.
        epsilon = torch.finfo(input.dtype).eps if eps is None else eps
        epsilon = torch.tensor(epsilon, device="cpu", dtype=input.dtype).item()
        dims = tuple(range(-len(normalized_shape), 0))
        values = input.float()
        inverse = torch.rsqrt(values.square().mean(dims, keepdim=True) + epsilon)
        normalized = (values * inverse).to(input.dtype)
        return normalized if weight is None else normalized * weight

    F.rms_norm = rms_norm


def install_offload(management):
    current = management.current_stream
    offload = management.get_offload_stream

    def current_stream(device):
        if device is not None and torch.device(device).type == "mlu":
            return torch.mlu.current_stream(device)
        return current(device)

    def offload_stream(device):
        if torch.device(device).type == "mlu" and device not in management.STREAMS:
            stream = torch.mlu.Stream(device=device, priority=0)
            stream.as_context = torch.mlu.stream
            management.STREAMS[device] = [stream]
            return stream
        return offload(device)

    management.current_stream = current_stream
    management.get_offload_stream = offload_stream


def prepare():
    from comfy import model_management
    from comfy.ldm.lightricks import model

    install_offload(model_management)
    install_embeddings(model)
    install_attention()
    install_rms_norm()


if __name__ == "__main__":
    run(prepare)
