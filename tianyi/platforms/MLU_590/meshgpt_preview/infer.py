"""Generate an OBJ mesh from a short text prompt on MLU590."""

import argparse
import hashlib
import json
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoModel, AutoTokenizer

from tianyi.platforms.MLU_590.precision import set_precision

DEVICE = "mlu:0"
MODEL_ID = "MarcusLoren/MeshGPT-preview"
MODEL_REVISION = "9946fdecfc29fbe58d82f75696e73b5a9969a9e4"
MODEL_SHA256 = "ab6f1d2ad4c62606829aaa4fd8f5417b11c8dd7a160e3db7fd7f67b1e2ea4b5a"
BGE_ID = "BAAI/bge-base-en-v1.5"
BGE_REVISION = "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"


def load_model():
    sys.modules["transformer_engine"] = None
    sys.modules["xformers"] = None
    from meshgpt_pytorch import MeshTransformer

    set_precision()
    torch.set_num_threads(4)
    repo = Path(
        snapshot_download(
            MODEL_ID,
            revision=MODEL_REVISION,
            allow_patterns=["config.json", "mesh-transformer.bin"],
        )
    )
    checkpoint = repo / "mesh-transformer.bin"
    with checkpoint.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != MODEL_SHA256:
            raise ValueError("MeshGPT checkpoint does not match the released model")
    bge = snapshot_download(
        BGE_ID,
        revision=BGE_REVISION,
        allow_patterns=["*.json", "*.txt", "model.safetensors"],
    )

    load = torch.load

    def load_checkpoint(path, *args, **kwargs):
        if (
            isinstance(path, (str, Path))
            and Path(path).resolve() == checkpoint.resolve()
        ):
            kwargs["weights_only"] = False
        return load(path, *args, **kwargs)

    def pinned_text_loader(loader, use_safetensors=False):
        def from_pretrained(name, *args, **kwargs):
            if name == BGE_ID:
                name = bge
                kwargs["local_files_only"] = True
                if use_safetensors:
                    kwargs["use_safetensors"] = True
            return loader(name, *args, **kwargs)

        return from_pretrained

    with ExitStack() as stack:
        stack.enter_context(patch.object(torch, "load", load_checkpoint))
        for cls in (AutoTokenizer, AutoConfig, AutoModel):
            loader = pinned_text_loader(cls.from_pretrained, cls is AutoModel)
            stack.enter_context(patch.object(cls, "from_pretrained", loader))
        model = MeshTransformer.from_pretrained(
            repo, local_files_only=True, strict=True
        )
    (adapter,) = model.conditioner.text_models
    adapter.model = adapter.model.to(DEVICE)
    return model.eval().to(DEVICE)


@torch.inference_mode()
def generate(model, prompt, seed, output):
    torch.manual_seed(seed)
    coordinates, mask = model.generate(
        texts=[prompt], temperature=0.0, max_seq_len=1500
    )
    faces = coordinates[0][mask[0]].detach().float().cpu()
    if not len(faces) or not torch.isfinite(faces).all():
        raise ValueError("MeshGPT returned an empty or nonfinite mesh")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as file:
        for vertex in faces.numpy().reshape(-1, 3):
            file.write("v " + " ".join(map(str, vertex)) + "\n")
        for first in range(1, 3 * len(faces) + 1, 3):
            file.write(f"f {first} {first + 1} {first + 2}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt")
    source.add_argument("--requests", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.requests:
        requests = [json.loads(line) for line in args.requests.read_text().splitlines()]
    elif args.output:
        requests = [vars(args)]
    else:
        parser.error("--prompt requires --output")
    model = load_model()
    for row in requests:
        generate(model, row["prompt"], row["seed"], Path(row["output"]))


if __name__ == "__main__":
    main()
