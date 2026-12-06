"""Convert the official DALL·E Mini Flax weights for min-dalle."""

from fcntl import LOCK_EX, flock
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from huggingface_hub import hf_hub_download
from torch.hub import get_dir


def download_flax(spec):
    source = Path(
        hf_hub_download(
            spec["repo_id"], "flax_model.msgpack", revision=spec["revision"]
        )
    )
    digest = sha256()
    with source.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != spec["sha256"]:
        raise ValueError(f"Unexpected Flax weights SHA-256 for {source}")
    return source


def convert_weights(model_dir, vqgan_dir):
    from min_dalle_flax.load_params import (
        convert_dalle_bart_torch_from_flax_params,
        load_dalle_bart_flax_params,
        load_vqgan_torch_params,
    )

    flax_params = load_dalle_bart_flax_params(model_dir)
    for name, expected in (("encoder", 149), ("decoder", 234)):
        state = convert_dalle_bart_torch_from_flax_params(
            flax_params.pop(name), layer_count=12, is_encoder=name == "encoder"
        )
        if len(state) != expected:
            raise ValueError(f"Expected {expected} {name} tensors, found {len(state)}")
        torch.save(state, model_dir / f"{name}.pt")
        del state

    state = load_vqgan_torch_params(vqgan_dir)
    if len(state) != 197:
        raise ValueError(f"Expected 197 VQGAN tensors, found {len(state)}")
    torch.save(state, vqgan_dir / "detoker.pt")


def prepare_weights(config):
    model, vqgan = config["checkpoint"], config["vqgan"]
    cache = Path(get_dir()) / "dalle-mini" / f"{model['revision']}-{vqgan['revision']}"
    cache.mkdir(parents=True, exist_ok=True)
    destination = cache / "pretrained"
    with (cache / "conversion.lock").open("a") as lock:
        flock(lock, LOCK_EX)
        if destination.is_dir():
            return destination
        with TemporaryDirectory(dir=cache) as temporary:
            root = Path(temporary) / "pretrained"
            model_dir = root / "dalle_bart_mini"
            vqgan_dir = root / "vqgan"
            for folder, spec in ((model_dir, model), (vqgan_dir, vqgan)):
                folder.mkdir(parents=True)
                (folder / "flax_model.msgpack").symlink_to(download_flax(spec))
            for name in ("vocab.json", "merges.txt"):
                (model_dir / name).symlink_to(
                    hf_hub_download(model["repo_id"], name, revision=model["revision"])
                )
            convert_weights(model_dir, vqgan_dir)
            for folder in (model_dir, vqgan_dir):
                (folder / "flax_model.msgpack").unlink()
            root.replace(destination)
    return destination
