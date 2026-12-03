"""Reconstruct ComfyUI tensors from the MLX affine Q4 checkpoint."""

import json
import math
import struct
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from filelock import FileLock
from huggingface_hub import constants

MAIN = "sulphur_distil_bf16_model.safetensors"
TEXT = "sulphur_text_encoder.safetensors"


def read_header(path):
    with path.open("rb") as source:
        size = struct.unpack("<Q", source.read(8))[0]
        return json.loads(source.read(size)), 8 + size


def comfy_key(name):
    name = name.removeprefix("transformer.")
    for old, new in (
        (".linear1.", ".linear_1."),
        (".linear2.", ".linear_2."),
        (".to_out.", ".to_out.0."),
    ):
        name = name.replace(old, new)
    for projection in ("ff", "audio_ff", "video_ff"):
        name = name.replace(f".{projection}.proj_in.", f".{projection}.net.0.proj.")
        name = name.replace(f".{projection}.proj_out.", f".{projection}.net.2.")
    return name


def source_tensors(checkpoint):
    tensors = {MAIN: {}, TEXT: {}}
    for name in ("transformer-distilled", "connector"):
        path = checkpoint / f"{name}.safetensors"
        header, start = read_header(path)
        mapped = np.memmap(path, mode="r", dtype=np.uint8)
        arrays = {}
        for key, spec in header.items():
            if key == "__metadata__":
                continue
            arrays[key] = np.ndarray(
                buffer=mapped,
                dtype={"BF16": "<u2", "U32": "<u4"}[spec["dtype"]],
                offset=start + spec["data_offsets"][0],
                shape=tuple(spec["shape"]),
            )
        for key, weights in arrays.items():
            if key.endswith((".scales", ".biases")):
                continue
            target = (
                comfy_key(key)
                if name == "transformer-distilled"
                else key.removeprefix("connector.")
            )
            dest = tensors[
                TEXT if target.startswith("text_embedding_projection.") else MAIN
            ]
            prefix = key.removesuffix(".weight")
            if weights.dtype.itemsize == 4:
                dest[target] = (
                    weights,
                    arrays[prefix + ".scales"],
                    arrays[prefix + ".biases"],
                )
            else:
                dest[target] = weights, None, None
    return tensors


def dequantize(packed, scales, biases):
    shifts = 4 * np.arange(8, dtype=np.uint32)
    codes = ((packed[:, :, None] >> shifts) & 15).reshape(len(packed), -1, 64)
    scales = (scales.astype(np.uint32) << 16).view(np.float32)
    biases = (biases.astype(np.uint32) << 16).view(np.float32)
    dense = codes.astype(np.float32) * scales[:, :, None] + biases[:, :, None]
    bits = dense.view(np.uint32)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype("<u2")


def output_header(tensors, metadata):
    entries = {"__metadata__": metadata}
    offset = 0
    for key, (weights, scales, _) in sorted(tensors.items()):
        shape = list(weights.shape)
        if scales is not None:
            shape[1] *= 8
        end = offset + 2 * math.prod(shape)
        entries[key] = {"dtype": "BF16", "shape": shape, "data_offsets": [offset, end]}
        offset = end
    raw = json.dumps(entries, separators=(",", ":"), ensure_ascii=False).encode()
    raw += b" " * (-len(raw) % 8)
    return struct.pack("<Q", len(raw)) + raw


def write_checkpoint(path, tensors, metadata):
    with path.open("wb") as dst:
        dst.write(output_header(tensors, metadata))
        for weights, scales, biases in (tensors[key] for key in sorted(tensors)):
            if scales is None:
                weights.tofile(dst)
                continue
            for start in range(0, len(weights), 8):
                rows = slice(start, start + 8)
                dequantize(weights[rows], scales[rows], biases[rows]).tofile(dst)


def prepare_checkpoint(work, config):
    revision = config["models"][0]["revision"]
    cache = Path(constants.HF_HOME) / "tianyi" / "sulphur_2_distill_mlx_q4" / revision
    cache.mkdir(parents=True, exist_ok=True)
    # Both files share the video VAE's metadata. Keep the original header order.
    fields = {
        MAIN: ("config", "license", "encrypted_wandb_properties", "model_version"),
        TEXT: ("license", "config", "model_version", "encrypted_wandb_properties"),
    }
    with FileLock(cache / "convert.lock"):
        missing = [name for name in fields if not (cache / name).is_file()]
        if missing:
            tensors = source_tensors(work / "models/diffusion_models")
            header, _ = read_header(work / "models/vae/sulphur_vae.safetensors")
            with TemporaryDirectory(dir=cache) as staging:
                for name in missing:
                    output = Path(staging) / name
                    metadata = {
                        key: header["__metadata__"][key] for key in fields[name]
                    }
                    write_checkpoint(output, tensors[name], metadata)
                    output.replace(cache / name)
    for folder, name in (("diffusion_models", MAIN), ("text_encoders", TEXT)):
        directory = work / "models" / folder
        directory.mkdir(exist_ok=True)
        (directory / name).symlink_to(cache / name)
