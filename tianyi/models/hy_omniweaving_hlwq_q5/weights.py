"""Download the Q5 release and reconstruct the three BF16 checkpoints."""

import json
import struct
from pathlib import Path

import requests
from filelock import FileLock
from huggingface_hub import hf_hub_url, snapshot_download
from huggingface_hub.constants import HF_HOME
from safetensors.torch import save_file

COMPONENTS = {
    "transformer": "transformer/diffusion_pytorch_model.safetensors",
    "text_encoder": "text_encoder/ckpt/text_encoder_model.safetensors",
    "qwen_llm": "text_encoder/llm/model.safetensors",
}


def tensor_shapes(base, filename):
    url = hf_hub_url(**base, filename=filename)
    # A bounded range reads the safetensors header without downloading BF16 weights.
    with requests.get(
        url, headers={"Range": "bytes=0-1048575"}, stream=True, timeout=60
    ) as response:
        response.raise_for_status()
        size = struct.unpack("<Q", response.raw.read(8))[0]
        header = json.loads(response.raw.read(size))
    return {
        key: tensor["shape"] for key, tensor in header.items() if key != "__metadata__"
    }


def write_component(root, name, filename, shapes, centroids, hadamard):
    from omniweaving_quant import dequant_component, trim_shapes

    tensors = dequant_component(
        str(root / f"polarquant/codes/{name}_codes.safetensors"),
        str(root / f"polarquant/bf16/{name}_bf16.safetensors"),
        "cuda",
        centroids,
        hadamard,
    )
    trim_shapes(tensors, shapes)
    output = root / filename
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".partial")
    save_file(tensors, str(temporary))
    if name == "qwen_llm":
        index = {
            "metadata": {
                "total_size": sum(
                    t.numel() * t.element_size() for t in tensors.values()
                )
            },
            "weight_map": dict.fromkeys(sorted(tensors), output.name),
        }
        output.with_suffix(".safetensors.index.json").write_text(
            json.dumps(index, indent=2) + "\n"
        )
    temporary.replace(output)


def cache_path(config):
    return (
        Path(HF_HOME)
        / "tianyi/hy_omniweaving_hlwq_q5"
        / config["checkpoint"]["revision"]
    )


def prepare_weights(config):
    from omniweaving_quant import build_H, get_centroids

    source = config["checkpoint"]
    root = cache_path(config)
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / ".prepare.lock")):
        pending = {
            name: filename
            for name, filename in COMPONENTS.items()
            if not (root / filename).is_file()
        }
        if not pending:
            return root
        snapshot_download(
            **source,
            local_dir=root,
            allow_patterns=[
                "config.json",
                "polarquant/*",
                "scheduler/*",
                "text_encoder/*",
                "transformer/*",
                "upsampler/*",
                "vae/*",
                "vision_encoder/*",
            ],
            ignore_patterns=["text_encoder/llm/model.safetensors.index.json"],
        )
        base = config["original"]
        text = tensor_shapes(base, COMPONENTS["text_encoder"])
        shapes = {
            "transformer": tensor_shapes(base, COMPONENTS["transformer"]),
            "text_encoder": text,
            # The Qwen export omits the outer prefix of the text encoder.
            "qwen_llm": {
                key.removeprefix("model."): v
                for key, v in text.items()
                if key.startswith("model.")
            },
        }
        centroids = get_centroids(5).to("cuda")
        hadamard = build_H(128).to("cuda")
        for name, filename in pending.items():
            write_component(root, name, filename, shapes[name], centroids, hadamard)
    return root


if __name__ == "__main__":
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    print(prepare_weights(config))
