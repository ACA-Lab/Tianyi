"""Rewrite instructions on CPU and edit images on C500 with DreamOmni2."""

import json
import subprocess
from contextlib import contextmanager
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

import torch
from diffusers.utils import load_image
from dreamomni2.pipeline_dreamomni2 import DreamOmni2Pipeline
from huggingface_hub import snapshot_download
from utils.vprocess import resizeinput

from tianyi.models.dreamomni2_gguf import infer
from tianyi.models.image_to_image import read_requests
from tianyi.models.modelscope_files import download_files


@contextmanager
def cpu_rewriter(weights, config):
    command = [
        "/opt/tianyi/llama-cpu/llama-server",
        "--model",
        str(weights / config["vlm"]),
        "--mmproj",
        str(weights / config["projector"]),
        "--device",
        "none",
        "--no-mmproj-offload",
        "--n-gpu-layers",
        "0",
        "--ctx-size",
        "32768",
        "--parallel",
        "1",
        "--threads",
        "8",
        "--host",
        "127.0.0.1",
        "--port",
        "8080",
        "--no-webui",
    ]
    client = build_opener(ProxyHandler({}))
    with subprocess.Popen(command) as server:
        try:
            infer.wait_until_ready(server, client)
            yield client
        finally:
            server.terminate()


def main():
    requests = read_requests(__doc__)
    model = Path(infer.__file__).parent
    config = json.loads((model / "config.json").read_text())
    weights = Path(
        snapshot_download(
            **config["checkpoint"],
            allow_patterns=[config["vlm"], config["projector"], config["edit_lora"]],
        )
    )
    base = json.loads((model.parent / "kontext_dev/base.json").read_text())
    pipe = DreamOmni2Pipeline.from_pretrained(
        download_files(**base), torch_dtype=torch.bfloat16, local_files_only=True
    ).to("cuda:0")
    pipe.load_lora_weights(
        str(weights), weight_name=config["edit_lora"], adapter_name="edit"
    )
    pipe.set_adapters(["edit"], adapter_weights=[1])

    with cpu_rewriter(weights, config) as client:
        for request in requests:
            source = Path(request["image"])
            seed = request["seed"]
            prompt = infer.rewrite_instruction(client, source, request["prompt"], seed)
            image = resizeinput(load_image(str(source)))
            output = Path(request["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            pipe(
                images=[image],
                height=image.height,
                width=image.width,
                prompt=prompt,
                generator=torch.Generator("cuda:0").manual_seed(seed),
                **config["sampling"],
            ).images[0].save(output)


if __name__ == "__main__":
    main()
