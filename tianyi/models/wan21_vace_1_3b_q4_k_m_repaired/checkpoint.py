"""Rebuild the archived GGUF by restoring one tensor from the native VACE model."""

import hashlib
import shutil
import struct
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

import numpy as np
from gguf import GGMLQuantizationType, GGUFReader
from huggingface_hub import constants, hf_hub_url, try_to_load_from_cache
from torch.hub import get_dir


def read_tensor(source):
    offset, length = source["offset"], source["length"]
    location = {key: source[key] for key in ("repo_id", "filename", "revision")}
    cached = try_to_load_from_cache(**location)
    if isinstance(cached, str):
        with open(cached, "rb") as stream:
            stream.seek(offset)
            data = stream.read(length)
    else:
        if constants.HF_HUB_OFFLINE:
            raise FileNotFoundError(
                f"Upstream checkpoint is missing from the offline cache: {source['repo_id']}"
            )
        request = Request(
            hf_hub_url(**location),
            headers={"Range": f"bytes={offset}-{offset + length - 1}"},
        )
        with urlopen(request) as response:
            if response.status != 206:
                raise ValueError(
                    "The Hugging Face endpoint did not return the requested tensor range"
                )
            data = response.read(length)
    if hashlib.sha256(data).hexdigest() != source["sha256"]:
        raise ValueError("The upstream tensor differs from the archived VACE tensor")
    # Widen the BF16 bits to FP32 exactly as in the archived GGUF.
    return (np.frombuffer(data, dtype="<u2").astype("<u4") << 16).tobytes()


def append_embedding(original, output, payload):
    reader = GGUFReader(original)
    header_end = max(
        t.field.offset + sum(p.nbytes for p in t.field.parts) for t in reader.tensors
    )
    data_length = original.stat().st_size - reader.data_offset
    alignment = reader.alignment
    tensor_offset = data_length + (-data_length % alignment)
    name = b"vace_patch_embedding.weight"
    # GGUF stores the native (1536, 96, 1, 2, 2) tensor dimensions in reverse.
    shape_and_type = struct.pack(
        "<I5QIQ", 5, 2, 2, 1, 96, 1536, GGMLQuantizationType.F32, tensor_offset
    )
    with original.open("rb") as source, output.open("wb") as dest:
        header = bytearray(source.read(header_end))
        struct.pack_into("<Q", header, 8, len(reader.tensors) + 1)
        dest.write(header)
        dest.write(struct.pack("<Q", len(name)) + name + shape_and_type)
        dest.write(bytes(-dest.tell() % alignment))
        source.seek(reader.data_offset)
        shutil.copyfileobj(source, dest, 8 * 1024**2)
        dest.write(bytes(tensor_offset - data_length))
        dest.write(payload)


def prepare_checkpoint(work, config):
    recipe = config["repair"]
    folder = work / "models/diffusion_models"
    corrected = (
        Path(get_dir()) / "vace-repaired" / recipe["sha256"] / recipe["filename"]
    )
    if not corrected.exists():
        corrected.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=corrected.parent) as tmp:
            part = Path(tmp) / corrected.name
            append_embedding(
                folder / recipe["original"], part, read_tensor(recipe["source"])
            )
            digest = hashlib.sha256()
            with part.open("rb") as file:
                for block in iter(lambda: file.read(8 * 1024**2), b""):
                    digest.update(block)
            if digest.hexdigest() != recipe["sha256"]:
                raise ValueError("Rebuilt GGUF differs from the scored checkpoint")
            part.replace(corrected)
    (folder / corrected.name).symlink_to(corrected)
